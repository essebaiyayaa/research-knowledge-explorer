"""Client GROBID : santé, timeout, retries, cache disque."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable
from xml.etree import ElementTree

import httpx

from rke.evaluation.io import sha256


class GrobidError(RuntimeError):
    """Échec d'appel ou de réponse GROBID."""


HttpPost = Callable[..., httpx.Response]
HttpGet = Callable[..., httpx.Response]


class GrobidClient:
    """Appelle GROBID et conserve le TEI brut en cache."""

    def __init__(
        self,
        base_url: str,
        cache_dir: Path,
        tei_dir: Path,
        *,
        timeout_seconds: float = 120,
        max_retries: int = 3,
        retry_backoff_seconds: float = 2,
        max_pdf_bytes: int = 20_971_520,
        health_timeout_seconds: float = 10,
        http_get: HttpGet | None = None,
        http_post: HttpPost | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_dir = cache_dir
        self.tei_dir = tei_dir
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.max_pdf_bytes = max_pdf_bytes
        self.health_timeout_seconds = health_timeout_seconds
        self._get = http_get or httpx.get
        self._post = http_post or httpx.post

    def is_alive(self) -> bool:
        try:
            response = self._get(f"{self.base_url}/api/isalive", timeout=self.health_timeout_seconds)
        except httpx.HTTPError:
            return False
        return response.status_code == 200 and response.text.strip().lower() == "true"

    def version(self) -> str:
        response = self._get(f"{self.base_url}/api/version", timeout=self.health_timeout_seconds)
        if response.status_code != 200 or not response.text.strip():
            raise GrobidError("La version GROBID est indisponible.")
        text = response.text.strip()
        if text.startswith("{"):
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                return text
            version = str(payload.get("version") or "").strip()
            return version or text
        return text

    def process_pdf(self, pdf_path: Path) -> dict[str, Any]:
        """Retourne le TEI, le hash du PDF et indique si le cache a servi."""

        if not pdf_path.is_file():
            raise GrobidError(f"PDF introuvable : {pdf_path}")
        size = pdf_path.stat().st_size
        if size > self.max_pdf_bytes:
            raise GrobidError(f"PDF trop volumineux : {size} octets.")
        digest = sha256(pdf_path)
        cache_path = self.cache_dir / f"{digest}.tei.xml"
        tei_path = self.tei_dir / f"{digest}.tei.xml"
        if cache_path.is_file():
            tei = cache_path.read_text(encoding="utf-8")
            self._validate_tei(tei)
            tei_path.parent.mkdir(parents=True, exist_ok=True)
            tei_path.write_text(tei, encoding="utf-8", newline="\n")
            return {"tei": tei, "pdf_sha256": digest, "tei_path": tei_path, "from_cache": True}

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with pdf_path.open("rb") as stream:
                    response = self._post(
                        f"{self.base_url}/api/processFulltextDocument",
                        files={"input": (pdf_path.name, stream, "application/pdf")},
                        data={
                            "segmentSentences": "1",
                            "includeRawCitations": "1",
                            "teiCoordinates": ["s", "head", "biblStruct", "figure"],
                        },
                        timeout=self.timeout_seconds,
                    )
            except httpx.HTTPError as error:
                last_error = error
            else:
                if response.status_code == 200 and response.text.strip():
                    tei = response.text
                    self._validate_tei(tei)
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    self.tei_dir.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(tei, encoding="utf-8", newline="\n")
                    tei_path.write_text(tei, encoding="utf-8", newline="\n")
                    return {"tei": tei, "pdf_sha256": digest, "tei_path": tei_path, "from_cache": False}
                body = response.text[:200]
                if "NO_BLOCKS" in response.text or "empty content" in response.text.lower():
                    raise GrobidError(f"GROBID a renvoyé HTTP {response.status_code} : {body}")
                last_error = GrobidError(
                    f"GROBID a renvoyé HTTP {response.status_code} : {body}"
                )
            if attempt + 1 < self.max_retries:
                time.sleep(self.retry_backoff_seconds * (2**attempt))
        raise GrobidError(f"Échec GROBID après {self.max_retries} tentatives : {last_error}")

    @staticmethod
    def _validate_tei(tei: str) -> None:
        try:
            root = ElementTree.fromstring(tei)
        except ElementTree.ParseError as error:
            raise GrobidError("La réponse GROBID n'est pas un XML TEI valide.") from error
        tag = root.tag.rsplit("}", 1)[-1]
        if tag != "TEI":
            raise GrobidError(f"La racine XML n'est pas TEI : {tag}")
