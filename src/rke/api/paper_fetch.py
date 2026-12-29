"""Find and download a paper's PDF from an identifier (arXiv ID, DOI, OpenAlex ID or URL).

Only open-access copies are fetched: arXiv directly, ACL Anthology DOIs from the
Anthology, any other DOI through OpenAlex's open-access locations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

USER_AGENT = "research-knowledge-explorer/0.1 (academic project; PDF ingestion)"

_ARXIV_NEW = re.compile(r"^(\d{4}\.\d{4,5})(v\d+)?$")
_ARXIV_OLD = re.compile(r"^([a-z\-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?$")
_DOI = re.compile(r"^10\.\d{4,9}/\S+$")
_OPENALEX = re.compile(r"^W\d+$", re.IGNORECASE)


class PaperFetchError(RuntimeError):
    """The identifier could not be resolved to a downloadable open-access PDF."""


@dataclass
class ParsedIdentifier:
    kind: str  # arxiv | doi | openalex | url
    value: str
    raw: str

    @property
    def display(self) -> str:
        prefix = {"arxiv": "arXiv:", "doi": "DOI ", "openalex": "OpenAlex ", "url": ""}[self.kind]
        return f"{prefix}{self.value}"


@dataclass
class ResolvedPaper:
    identifier: ParsedIdentifier
    pdf_urls: list[str]
    title: str | None = None
    notes: list[str] = field(default_factory=list)


def parse_identifier(raw: str) -> ParsedIdentifier:
    text = raw.strip().strip("<>").strip()
    if not text:
        raise PaperFetchError("Empty identifier.")
    lowered = text.lower()

    for prefix in ("arxiv:", "arxiv "):
        if lowered.startswith(prefix):
            text = text[len(prefix):].strip()
            lowered = text.lower()
            break

    url_match = re.match(r"^https?://(?:www\.|export\.)?arxiv\.org/(?:abs|pdf)/([^?#]+?)(?:\.pdf)?/?$", text, re.I)
    if url_match:
        text = url_match.group(1)
    elif re.match(r"^https?://(dx\.)?doi\.org/", text, re.I):
        text = re.sub(r"^https?://(dx\.)?doi\.org/", "", text, flags=re.I)
    elif re.match(r"^https?://openalex\.org/", text, re.I):
        text = text.rsplit("/", 1)[-1]
    elif lowered.startswith("doi:"):
        text = text[4:].strip()

    match = _ARXIV_NEW.match(text) or _ARXIV_OLD.match(text)
    if match:
        return ParsedIdentifier("arxiv", match.group(1) + (match.group(2) or ""), raw)
    if _DOI.match(text):
        doi = text.rstrip(".")
        arxiv_doi = re.match(r"^10\.48550/arxiv\.(.+)$", doi, re.I)
        if arxiv_doi:
            return ParsedIdentifier("arxiv", arxiv_doi.group(1), raw)
        return ParsedIdentifier("doi", doi, raw)
    if _OPENALEX.match(text):
        return ParsedIdentifier("openalex", text.upper(), raw)
    if re.match(r"^https?://\S+$", text):
        return ParsedIdentifier("url", text, raw)
    raise PaperFetchError(
        f"“{raw.strip()}” is not an arXiv ID, DOI, OpenAlex ID or link."
    )


def _arxiv_pdf(arxiv_id: str) -> str:
    return f"https://arxiv.org/pdf/{arxiv_id}"


def _openalex_pdf_urls(work: dict[str, Any]) -> tuple[list[str], str | None]:
    urls: list[str] = []
    ids = work.get("ids") or {}
    locations = [work.get("best_oa_location") or {}] + list(work.get("locations") or [])
    for loc in locations:
        if not loc:
            continue
        pdf = loc.get("pdf_url")
        if pdf:
            urls.append(pdf)
        landing = loc.get("landing_page_url") or ""
        arxiv = re.search(r"arxiv\.org/abs/([^?#/]+(?:/\d+)?)", landing)
        if arxiv:
            urls.append(_arxiv_pdf(arxiv.group(1)))
    oa_url = (work.get("open_access") or {}).get("oa_url")
    if oa_url:
        urls.append(oa_url)
    doi = (ids.get("doi") or work.get("doi") or "").replace("https://doi.org/", "")
    if doi:
        urls.extend(_acl_urls(doi))
    return list(dict.fromkeys(urls)), work.get("title") or work.get("display_name")


def _acl_urls(doi: str) -> list[str]:
    match = re.match(r"^10\.18653/v1/(.+)$", doi, re.I)
    if not match:
        return []
    anthology_id = match.group(1)
    upper = anthology_id.upper() if re.match(r"^[a-z]\d{2}-\d{4}$", anthology_id, re.I) else anthology_id
    return [f"https://aclanthology.org/{upper}.pdf"]


def resolve_paper(
    identifier: ParsedIdentifier,
    *,
    openalex_url: str = "https://api.openalex.org",
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> ResolvedPaper:
    if identifier.kind == "arxiv":
        return ResolvedPaper(identifier, [_arxiv_pdf(identifier.value)])
    if identifier.kind == "url":
        return ResolvedPaper(identifier, [identifier.value])

    path = f"/works/doi:{identifier.value}" if identifier.kind == "doi" else f"/works/{identifier.value}"
    params: dict[str, Any] = {"select": "id,title,display_name,doi,ids,best_oa_location,locations,open_access"}
    if api_key:
        params["api_key"] = api_key
    own = client is None
    http = client or httpx.Client(timeout=30, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    try:
        response = http.get(f"{openalex_url.rstrip('/')}{path}", params=params)
    except httpx.HTTPError as error:
        fallback = _acl_urls(identifier.value) if identifier.kind == "doi" else []
        if fallback:
            return ResolvedPaper(identifier, fallback, notes=[f"OpenAlex unreachable ({error})"])
        raise PaperFetchError(f"Could not reach OpenAlex to look up {identifier.display}.") from error
    finally:
        if own:
            http.close()
    if response.status_code == 404:
        raise PaperFetchError(f"{identifier.display} was not found on OpenAlex.")
    if response.status_code != 200:
        raise PaperFetchError(f"OpenAlex lookup for {identifier.display} failed (HTTP {response.status_code}).")
    urls, title = _openalex_pdf_urls(response.json())
    if not urls:
        raise PaperFetchError(
            f"No free PDF found for {identifier.display}. It may be paywalled: download it yourself and upload the file."
        )
    return ResolvedPaper(identifier, urls, title=title)


def download_pdf(
    resolved: ResolvedPaper,
    target_dir: Path,
    *,
    max_bytes: int = 20 * 1024 * 1024,
    client: httpx.Client | None = None,
    on_progress: Callable[[int, int | None], None] | None = None,
) -> Path:
    """Try each candidate URL until one returns a real PDF; stream it to disk."""

    target_dir.mkdir(parents=True, exist_ok=True)
    own = client is None
    http = client or httpx.Client(timeout=60, headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    errors: list[str] = []
    try:
        for url in resolved.pdf_urls:
            try:
                with http.stream("GET", url) as response:
                    if response.status_code != 200:
                        errors.append(f"{url}: HTTP {response.status_code}")
                        continue
                    total = response.headers.get("content-length")
                    total_bytes = int(total) if total and total.isdigit() else None
                    if total_bytes and total_bytes > max_bytes:
                        errors.append(f"{url}: larger than {max_bytes // (1024 * 1024)} MB")
                        continue
                    chunks: list[bytes] = []
                    size = 0
                    for chunk in response.iter_bytes(64 * 1024):
                        size += len(chunk)
                        if size > max_bytes:
                            break
                        chunks.append(chunk)
                        if on_progress:
                            on_progress(size, total_bytes)
                    if size > max_bytes:
                        errors.append(f"{url}: larger than {max_bytes // (1024 * 1024)} MB")
                        continue
                    content = b"".join(chunks)
                    if not content.startswith(b"%PDF"):
                        errors.append(f"{url}: not a PDF (probably a landing page)")
                        continue
                    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", resolved.identifier.value)[:80] or "paper"
                    path = target_dir / f"{stem}.pdf"
                    path.write_bytes(content)
                    return path
            except httpx.HTTPError as error:
                errors.append(f"{url}: {error.__class__.__name__}")
    finally:
        if own:
            http.close()
    detail = "; ".join(errors[:3])
    raise PaperFetchError(
        f"Could not download a PDF for {resolved.identifier.display}. Tried {len(resolved.pdf_urls)} link(s) ({detail})."
    )
