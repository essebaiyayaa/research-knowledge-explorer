"""Résolution bibliographique GROBID puis OpenAlex, sans écrasement silencieux."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from rke.ingestion.openalex import OpenAlexClient


SELECT_WORK = (
    "id,doi,ids,display_name,title,publication_year,authorships,is_authors_truncated,referenced_works,referenced_works_count"
)


def normalize_title(value: str | None) -> str:
    text = unicodedata.normalize("NFKC", value or "")
    text = text.casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_person(value: str | None) -> str:
    text = unicodedata.normalize("NFKC", value or "")
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip().casefold()
    return text


def first_author_agrees(grobid_name: str | None, work: dict[str, Any]) -> bool:
    authorships = work.get("authorships") or []
    if not grobid_name or not authorships:
        return False
    first = authorships[0]
    candidate = first.get("raw_author_name") or ((first.get("author") or {}).get("display_name"))
    left = normalize_person(grobid_name)
    right = normalize_person(candidate)
    if not left or not right:
        return False
    if left == right:
        return True
    return left.split()[-1] == right.split()[-1] and left.split()[0][:1] == right.split()[0][:1]


def _openalex_id(value: str | None) -> str | None:
    if not value:
        return None
    return value.rstrip("/").rsplit("/", 1)[-1]


def _source(grobid_value: Any, openalex_value: Any) -> str | None:
    if grobid_value and openalex_value:
        return "both"
    if openalex_value:
        return "openalex"
    if grobid_value:
        return "grobid"
    return None


def _retained(grobid_value: Any, openalex_value: Any) -> Any:
    return openalex_value if openalex_value not in {None, ""} else grobid_value


def extract_work(work: dict[str, Any]) -> dict[str, Any]:
    authors = []
    for authorship in work.get("authorships") or []:
        author = authorship.get("author") or {}
        institutions = []
        for institution in authorship.get("institutions") or []:
            institutions.append(
                {
                    "name": institution.get("display_name"),
                    "openalex_id": _openalex_id(institution.get("id")),
                    "ror": institution.get("ror"),
                }
            )
        authors.append(
            {
                "name": author.get("display_name") or authorship.get("raw_author_name"),
                "raw_author_name": authorship.get("raw_author_name"),
                "openalex_id": _openalex_id(author.get("id")),
                "orcid": author.get("orcid"),
                "institutions": institutions,
            }
        )
    ids = work.get("ids") or {}
    doi = work.get("doi") or ids.get("doi")
    if isinstance(doi, str) and doi.startswith("https://doi.org/"):
        doi = doi[len("https://doi.org/") :]
    arxiv = ids.get("arxiv")
    if isinstance(arxiv, str) and "arxiv.org/abs/" in arxiv:
        arxiv = arxiv.rsplit("/abs/", 1)[-1]
    return {
        "openalex_id": _openalex_id(work.get("id")),
        "title": work.get("display_name") or work.get("title"),
        "year": work.get("publication_year"),
        "doi": doi,
        "arxiv_id": arxiv,
        "authors": authors,
        "referenced_works": [_openalex_id(item) for item in (work.get("referenced_works") or []) if item],
        "referenced_works_count": work.get("referenced_works_count"),
    }


def _results(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if "results" in payload:
        return list(payload.get("results") or [])
    if payload.get("id"):
        return [payload]
    return []


def resolve_document_sync(
    client: OpenAlexClient | None,
    parsed: dict[str, Any],
    *,
    no_openalex: bool = False,
) -> dict[str, Any]:
    grobid_authors = parsed.get("authors") or []
    first_author = grobid_authors[0]["name"] if grobid_authors else None
    base = {
        "match_method": "unresolved",
        "status": "unresolved" if no_openalex or client is None else "done",
        "openalex_id": None,
        "work": None,
        "metadata_source": {},
        "match_trace": [],
        "grobid_reference_count": len(parsed.get("references") or []),
    }
    if no_openalex or client is None:
        base["metadata_source"] = {
            key: "grobid"
            for key, value in (
                ("title", parsed.get("title")),
                ("doi", parsed.get("doi")),
                ("arxiv_id", parsed.get("arxiv_id")),
            )
            if value
        }
        return base

    work = None
    method = "unresolved"
    if parsed.get("doi"):
        payload = client.get_sync(f"/works/doi:{parsed['doi']}", {"select": SELECT_WORK})
        found = _results(payload)
        base["match_trace"].append({"method": "doi", "n_results": len(found)})
        if len(found) == 1:
            work = found[0]
            method = "doi"
    if work is None and parsed.get("arxiv_id"):
        payload = client.get_sync(f"/works/arxiv:{parsed['arxiv_id']}", {"select": SELECT_WORK})
        found = _results(payload)
        base["match_trace"].append({"method": "arxiv", "n_results": len(found)})
        if len(found) == 1:
            work = found[0]
            method = "arxiv"
        elif len(found) > 1:
            base["match_trace"].append({"method": "arxiv", "rejected": "plusieurs oeuvres"})
    if work is None and parsed.get("title"):
        filters = [f"title.search:{parsed['title']}"]
        if parsed.get("year"):
            filters.append(f"publication_year:{parsed['year']}")
        if first_author:
            filters.append(f'raw_author_name.search:"{first_author}"')
        payload = client.get_sync(
            "/works",
            {"filter": ",".join(filters), "per_page": 25, "select": SELECT_WORK},
        )
        found = _results(payload)
        accepted = [
            item
            for item in found
            if normalize_title(item.get("display_name") or item.get("title")) == normalize_title(parsed.get("title"))
            and first_author_agrees(first_author, item)
        ]
        base["match_trace"].append(
            {"method": "title", "n_results": len(found), "n_accepted": len(accepted)}
        )
        if len(accepted) == 1:
            work = accepted[0]
            method = "title"
        elif len(accepted) > 1:
            base["match_trace"].append({"method": "title", "rejected": "plusieurs titres et auteurs concordants"})

    if work is None:
        base["status"] = "unresolved"
        base["metadata_source"] = {
            key: "grobid"
            for key, value in (
                ("title", parsed.get("title")),
                ("doi", parsed.get("doi")),
                ("arxiv_id", parsed.get("arxiv_id")),
            )
            if value
        }
        return base

    extracted = extract_work(work)
    if extracted["openalex_id"] and work.get("is_authors_truncated"):
        full = client.get_sync(f"/works/{extracted['openalex_id']}", {"select": SELECT_WORK})
        extracted = extract_work(full)
        work = full

    title = _retained(parsed.get("title"), extracted.get("title"))
    doi = _retained(parsed.get("doi"), extracted.get("doi"))
    arxiv_id = _retained(parsed.get("arxiv_id"), extracted.get("arxiv_id"))
    year = extracted.get("year")
    authors = extracted["authors"] or [
        {
            "name": author["name"],
            "openalex_id": None,
            "orcid": None,
            "institutions": author.get("institutions") or [],
        }
        for author in grobid_authors
    ]
    if extracted["authors"]:
        grobid_by_name = {normalize_person(author["name"]): author for author in grobid_authors}
        for author in authors:
            fallback = grobid_by_name.get(normalize_person(author.get("name")))
            if fallback and not author.get("institutions"):
                author["institutions"] = fallback.get("institutions") or []
                author["institutions_source"] = "grobid"
            else:
                author["institutions_source"] = "openalex" if author.get("institutions") else None

    return {
        "match_method": method,
        "status": "done",
        "openalex_id": extracted["openalex_id"],
        "work": extracted,
        "title": title,
        "doi": doi,
        "arxiv_id": arxiv_id,
        "year": year,
        "authors": authors,
        "referenced_works": extracted["referenced_works"],
        "grobid_reference_count": len(parsed.get("references") or []),
        "metadata_source": {
            key: source
            for key, source in (
                ("title", _source(parsed.get("title"), extracted.get("title"))),
                ("doi", _source(parsed.get("doi"), extracted.get("doi"))),
                ("arxiv_id", _source(parsed.get("arxiv_id"), extracted.get("arxiv_id"))),
                ("year", _source(parsed.get("year"), extracted.get("year"))),
                ("openalex_id", "openalex"),
                ("authors", "both" if grobid_authors and extracted["authors"] else ("openalex" if extracted["authors"] else "grobid")),
            )
            if source
        },
        "match_trace": base["match_trace"],
        "priority": "openalex",
    }


async def resolve_document(
    client: OpenAlexClient | None,
    parsed: dict[str, Any],
    *,
    no_openalex: bool = False,
) -> dict[str, Any]:
    grobid_authors = parsed.get("authors") or []
    first_author = grobid_authors[0]["name"] if grobid_authors else None
    base = {
        "match_method": "unresolved",
        "status": "unresolved" if no_openalex or client is None else "done",
        "openalex_id": None,
        "work": None,
        "metadata_source": {},
        "match_trace": [],
        "grobid_reference_count": len(parsed.get("references") or []),
    }
    if no_openalex or client is None:
        base["metadata_source"] = {
            key: "grobid"
            for key, value in (
                ("title", parsed.get("title")),
                ("doi", parsed.get("doi")),
                ("arxiv_id", parsed.get("arxiv_id")),
            )
            if value
        }
        return base

    work = None
    method = "unresolved"
    if parsed.get("doi"):
        payload = await client.get(f"/works/doi:{parsed['doi']}", {"select": SELECT_WORK})
        found = _results(payload)
        base["match_trace"].append({"method": "doi", "n_results": len(found)})
        if len(found) == 1:
            work = found[0]
            method = "doi"
    if work is None and parsed.get("arxiv_id"):
        payload = await client.get(f"/works/arxiv:{parsed['arxiv_id']}", {"select": SELECT_WORK})
        found = _results(payload)
        base["match_trace"].append({"method": "arxiv", "n_results": len(found)})
        if len(found) == 1:
            work = found[0]
            method = "arxiv"
        elif len(found) > 1:
            base["match_trace"].append({"method": "arxiv", "rejected": "plusieurs oeuvres"})
    if work is None and parsed.get("title"):
        filters = [f"title.search:{parsed['title']}"]
        if parsed.get("year"):
            filters.append(f"publication_year:{parsed['year']}")
        if first_author:
            filters.append(f'raw_author_name.search:"{first_author}"')
        payload = await client.get(
            "/works",
            {"filter": ",".join(filters), "per_page": 25, "select": SELECT_WORK},
        )
        found = _results(payload)
        accepted = [
            item
            for item in found
            if normalize_title(item.get("display_name") or item.get("title")) == normalize_title(parsed.get("title"))
            and first_author_agrees(first_author, item)
        ]
        base["match_trace"].append(
            {"method": "title", "n_results": len(found), "n_accepted": len(accepted)}
        )
        if len(accepted) == 1:
            work = accepted[0]
            method = "title"
        elif len(accepted) > 1:
            base["match_trace"].append({"method": "title", "rejected": "plusieurs titres et auteurs concordants"})

    if work is None:
        base["status"] = "unresolved"
        base["metadata_source"] = {
            key: "grobid"
            for key, value in (
                ("title", parsed.get("title")),
                ("doi", parsed.get("doi")),
                ("arxiv_id", parsed.get("arxiv_id")),
            )
            if value
        }
        return base

    extracted = extract_work(work)
    if extracted["openalex_id"] and "authorships" in work and work.get("is_authors_truncated"):
        full = await client.get(f"/works/{extracted['openalex_id']}", {"select": SELECT_WORK})
        extracted = extract_work(full)
        work = full

    title = _retained(parsed.get("title"), extracted.get("title"))
    doi = _retained(parsed.get("doi"), extracted.get("doi"))
    arxiv_id = _retained(parsed.get("arxiv_id"), extracted.get("arxiv_id"))
    year = extracted.get("year")
    authors = extracted["authors"] or [
        {
            "name": author["name"],
            "openalex_id": None,
            "orcid": None,
            "institutions": author.get("institutions") or [],
        }
        for author in grobid_authors
    ]
    if extracted["authors"]:
        grobid_by_name = {normalize_person(author["name"]): author for author in grobid_authors}
        for author in authors:
            fallback = grobid_by_name.get(normalize_person(author.get("name")))
            if fallback and not author.get("institutions"):
                author["institutions"] = fallback.get("institutions") or []
                author["institutions_source"] = "grobid"
            else:
                author["institutions_source"] = "openalex" if author.get("institutions") else None

    return {
        "match_method": method,
        "status": "done",
        "openalex_id": extracted["openalex_id"],
        "work": extracted,
        "title": title,
        "doi": doi,
        "arxiv_id": arxiv_id,
        "year": year,
        "authors": authors,
        "referenced_works": extracted["referenced_works"],
        "grobid_reference_count": len(parsed.get("references") or []),
        "metadata_source": {
            key: source
            for key, source in (
                ("title", _source(parsed.get("title"), extracted.get("title"))),
                ("doi", _source(parsed.get("doi"), extracted.get("doi"))),
                ("arxiv_id", _source(parsed.get("arxiv_id"), extracted.get("arxiv_id"))),
                ("year", _source(parsed.get("year"), extracted.get("year"))),
                ("openalex_id", "openalex"),
                ("authors", "both" if grobid_authors and extracted["authors"] else ("openalex" if extracted["authors"] else "grobid")),
            )
            if source
        },
        "match_trace": base["match_trace"],
        "priority": "openalex",
    }
