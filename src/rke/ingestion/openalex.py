"""Client OpenAlex asynchrone : clé, cache, retries, débit, traces."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from rke.ingestion.secrets import load_openalex_key, url_without_secret


class OpenAlexError(RuntimeError):
    """Échec d'appel ou de réponse OpenAlex."""


class MissingOpenAlexKey(OpenAlexError):
    """La clé OpenAlex est absente."""


def normalize_query(path: str, params: dict[str, Any] | None) -> str:
    items = []
    for key, value in sorted((params or {}).items()):
        if key.lower() == "api_key" or value is None:
            continue
        items.append((key, str(value)))
    query = urlencode(items)
    return f"{path}?{query}" if query else path


class OpenAlexClient:
    """Interroge OpenAlex et conserve les réponses brutes hors de la clé."""

    def __init__(
        self,
        base_url: str,
        cache_dir: Path,
        *,
        api_key: str | None,
        timeout_seconds: float = 30,
        max_retries: int = 3,
        retry_backoff_seconds: float = 2,
        retry_status_codes: list[int] | None = None,
        requests_per_second: float = 10,
        transport: httpx.AsyncBaseTransport | None = None,
        sync_transport: httpx.BaseTransport | None = None,
        require_key: bool = True,
    ) -> None:
        if require_key and not api_key:
            raise MissingOpenAlexKey(
                "OPENALEX_API_KEY est absente. Relancer avec --no-openalex pour continuer sans OpenAlex."
            )
        self.base_url = base_url.rstrip("/")
        self.cache_dir = cache_dir
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.retry_status_codes = set(retry_status_codes or [429, 409])
        self.min_interval = 1.0 / requests_per_second if requests_per_second else 0.0
        self.transport = transport
        self.sync_transport = sync_transport
        self.trace_path = cache_dir / "trace.jsonl"
        self._last_request = 0.0
        self.request_count = 0

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            return {}
        return {"Authorization": f"Bearer {self.api_key}"}

    def _cache_path(self, normalized: str) -> Path:
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _write_trace(self, record: dict[str, Any]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        safe = {key: value for key, value in record.items() if key.lower() not in {"authorization", "api_key"}}
        if "url" in safe:
            safe["url"] = url_without_secret(str(safe["url"]))
        with self.trace_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(safe, ensure_ascii=False) + "\n")

    async def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        normalized = normalize_query(path, params)
        cache_path = self._cache_path(normalized)
        public_url = url_without_secret(f"{self.base_url}{normalized}")
        if cache_path.is_file():
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            self._write_trace(
                {
                    "url": public_url,
                    "status_code": payload.get("status_code"),
                    "duration_seconds": 0,
                    "cache_hit": True,
                }
            )
            return payload["body"]

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            await self._throttle()
            started = time.perf_counter()
            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout_seconds, transport=self.transport
                ) as client:
                    response = await client.get(
                        f"{self.base_url}{path}",
                        params={key: value for key, value in (params or {}).items() if key.lower() != "api_key"},
                        headers=self._headers(),
                    )
            except httpx.HTTPError as error:
                last_error = error
                self._write_trace(
                    {
                        "url": public_url,
                        "status_code": None,
                        "duration_seconds": time.perf_counter() - started,
                        "cache_hit": False,
                    }
                )
            else:
                self.request_count += 1
                duration = time.perf_counter() - started
                self._write_trace(
                    {
                        "url": public_url,
                        "status_code": response.status_code,
                        "duration_seconds": duration,
                        "cache_hit": False,
                    }
                )
                if response.status_code in self.retry_status_codes:
                    last_error = OpenAlexError(
                        f"OpenAlex a renvoyé HTTP {response.status_code} après {attempt + 1} tentative(s)."
                    )
                elif response.status_code == 404:
                    body = {}
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(
                        json.dumps({"status_code": 404, "body": body}, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    return body
                elif response.status_code >= 400:
                    raise OpenAlexError(f"OpenAlex a renvoyé HTTP {response.status_code}.")
                else:
                    body = response.json()
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(
                        json.dumps({"status_code": response.status_code, "body": body}, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    return body
            if attempt + 1 < self.max_retries:
                await asyncio.sleep(self.retry_backoff_seconds * (2**attempt))
        raise OpenAlexError(f"Échec OpenAlex après {self.max_retries} tentatives : {last_error}")

    async def _throttle(self) -> None:
        if self.min_interval <= 0:
            return
        elapsed = time.perf_counter() - self._last_request
        if elapsed < self.min_interval:
            await asyncio.sleep(self.min_interval - elapsed)
        self._last_request = time.perf_counter()

    def get_sync(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        normalized = normalize_query(path, params)
        cache_path = self._cache_path(normalized)
        public_url = url_without_secret(f"{self.base_url}{normalized}")
        if cache_path.is_file():
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            self._write_trace(
                {
                    "url": public_url,
                    "status_code": payload.get("status_code"),
                    "duration_seconds": 0,
                    "cache_hit": True,
                }
            )
            return payload["body"]

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            elapsed = time.perf_counter() - self._last_request
            if self.min_interval > 0 and elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self._last_request = time.perf_counter()
            started = time.perf_counter()
            try:
                with httpx.Client(timeout=self.timeout_seconds, transport=self.sync_transport) as client:
                    response = client.get(
                        f"{self.base_url}{path}",
                        params={key: value for key, value in (params or {}).items() if key.lower() != "api_key"},
                        headers=self._headers(),
                    )
            except httpx.HTTPError as error:
                last_error = error
                self._write_trace(
                    {
                        "url": public_url,
                        "status_code": None,
                        "duration_seconds": time.perf_counter() - started,
                        "cache_hit": False,
                    }
                )
            else:
                self.request_count += 1
                duration = time.perf_counter() - started
                self._write_trace(
                    {
                        "url": public_url,
                        "status_code": response.status_code,
                        "duration_seconds": duration,
                        "cache_hit": False,
                    }
                )
                if response.status_code in self.retry_status_codes:
                    last_error = OpenAlexError(
                        f"OpenAlex a renvoyé HTTP {response.status_code} après {attempt + 1} tentative(s)."
                    )
                elif response.status_code == 404:
                    body = {}
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(
                        json.dumps({"status_code": 404, "body": body}, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    return body
                elif response.status_code >= 400:
                    raise OpenAlexError(f"OpenAlex a renvoyé HTTP {response.status_code}.")
                else:
                    body = response.json()
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(
                        json.dumps({"status_code": response.status_code, "body": body}, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    return body
            if attempt + 1 < self.max_retries:
                time.sleep(self.retry_backoff_seconds * (2**attempt))
        raise OpenAlexError(f"Échec OpenAlex après {self.max_retries} tentatives : {last_error}")


def build_openalex_client(
    project: Path,
    config: dict[str, Any],
    *,
    no_openalex: bool = False,
    api_key: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> OpenAlexClient | None:
    if no_openalex:
        return None
    key = api_key if api_key is not None else load_openalex_key(project / ".env")
    codes = config.get("openalex_retry_status_codes") or [429, 409]
    if isinstance(codes, str):
        codes = [int(part) for part in codes.split(",") if part]
    else:
        codes = [int(code) for code in codes]
    return OpenAlexClient(
        str(config.get("openalex_url") or "https://api.openalex.org"),
        project / "data" / "interim" / "ingestion" / "openalex",
        api_key=key,
        timeout_seconds=float(config.get("openalex_timeout_seconds", 30)),
        max_retries=int(config.get("openalex_max_retries", 3)),
        retry_backoff_seconds=float(config.get("openalex_retry_backoff_seconds", 2)),
        retry_status_codes=codes,
        requests_per_second=float(config.get("openalex_requests_per_second", 10)),
        transport=transport,
        require_key=True,
    )
