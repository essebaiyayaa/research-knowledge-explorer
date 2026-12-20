"""Parseur TEI GROBID vers les enregistrements du contrat."""

from __future__ import annotations

import re
from typing import Any
from xml.etree import ElementTree

from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

from rke.ids import safe_record_component
from rke.ingestion.metadata import (
    is_appendix_heading,
    is_excluded_section,
    is_pseudo_section_title,
    nfkc,
    parse_arxiv_id,
)


TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}
DetectorFactory.seed = 0
DEFAULT_KEY_KEYWORDS = [
    "method",
    "model",
    "approach",
    "experiment",
    "evaluation",
    "result",
    "dataset",
    "data",
    "implementation",
    "analysis",
    "discussion",
    "baseline",
    "ablation",
    "architecture",
    "setup",
    "construction",
]
DEFAULT_KEY_EXCLUDE = [
    "related work",
    "reference",
    "references",
    "bibliography",
    "acknowledgment",
    "acknowledgement",
    "acknowledgments",
    "acknowledgements",
    "appendix",
]


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _text(element: ElementTree.Element | None) -> str:
    if element is None:
        return ""
    return "".join(element.itertext()).strip()


def _page_from_coords(coords: str | None) -> int | None:
    if not coords:
        return None
    first = coords.split(";", 1)[0].split(",", 1)[0].strip()
    try:
        page = int(float(first))
    except ValueError:
        return None
    return page if page >= 1 else None


def _author_name(author: ElementTree.Element) -> str | None:
    pers = author.find("tei:persName", TEI_NS)
    if pers is None:
        name = _text(author)
        return name or None
    parts = [_text(node) for node in pers if _local(node.tag) in {"forename", "surname", "roleName"}]
    name = " ".join(part for part in parts if part)
    return name or _text(pers) or None


def _institutions(author: ElementTree.Element) -> list[dict[str, Any]]:
    institutions: list[dict[str, Any]] = []
    seen: set[str] = set()
    for affiliation in author.findall("tei:affiliation", TEI_NS):
        for org in affiliation.findall(".//tei:orgName", TEI_NS):
            name = _text(org)
            if name and name not in seen:
                seen.add(name)
                institutions.append({"name": name, "openalex_id": None})
    return institutions


def _reference(bibl: ElementTree.Element) -> dict[str, Any]:
    title = None
    doi = None
    for node in bibl.iter():
        local = _local(node.tag)
        if local == "title" and title is None:
            title = _text(node) or None
        if local == "idno" and (node.get("type") or "").lower() == "doi" and doi is None:
            doi = _text(node) or None
    raw = None
    note = bibl.find("tei:note[@type='raw_reference']", TEI_NS)
    if note is not None:
        raw = _text(note) or None
    display = nfkc(title or raw)
    return {
        "openalex_id": None,
        "doi": doi,
        "title": display,
        "title_raw": title or raw,
    }


class TeiParser:
    """Extrait métadonnées, sections, phrases et références d'un TEI GROBID."""

    def parse(self, tei: str) -> dict[str, Any]:
        root = ElementTree.fromstring(tei)
        header = root.find("tei:teiHeader", TEI_NS)
        title_raw = _text(root.find(".//tei:titleStmt/tei:title", TEI_NS)) or None
        title = nfkc(title_raw)
        doi = None
        arxiv_raw = None
        idno_root = header if header is not None else root
        for idno in idno_root.findall(".//tei:idno", TEI_NS):
            kind = (idno.get("type") or "").lower()
            value = _text(idno)
            if kind == "doi" and value and doi is None:
                doi = value
            if kind in {"arxiv", "arxiv preprint"} and value and arxiv_raw is None:
                arxiv_raw = value
        arxiv = parse_arxiv_id(arxiv_raw)
        authors = []
        author_root = header if header is not None else root
        for author in author_root.findall(".//tei:sourceDesc//tei:author", TEI_NS):
            name_raw = _author_name(author)
            if name_raw:
                institutions = []
                for item in _institutions(author):
                    institutions.append(
                        {
                            "name": nfkc(item["name"]),
                            "name_raw": item["name"],
                            "openalex_id": None,
                        }
                    )
                authors.append(
                    {
                        "name": nfkc(name_raw),
                        "name_raw": name_raw,
                        "openalex_id": None,
                        "orcid": None,
                        "institutions": institutions,
                    }
                )
        abstract_node = root.find(".//tei:profileDesc/tei:abstract", TEI_NS)
        abstract = _text(abstract_node) or None
        sections = self._sections(root, abstract_node)
        sentences = [sentence for section in sections for sentence in section["sentences"]]
        references = [_reference(bibl) for bibl in root.findall(".//tei:listBibl/tei:biblStruct", TEI_NS)]
        language = self._language(abstract or " ".join(item["text"] for item in sentences[:8]))
        has_text = bool(abstract) or bool(sentences)
        figure_sentences = self._figure_or_table_sentences(root)
        pages = [item["page"] for item in sentences if item.get("page")]
        for node in root.iter():
            page = _page_from_coords(node.get("coords"))
            if page:
                pages.append(page)
        return {
            "title": title,
            "title_raw": title_raw,
            "doi": doi,
            "arxiv_id": arxiv["arxiv_id"],
            "arxiv_version": arxiv["arxiv_version"],
            "arxiv_category": arxiv["arxiv_category"],
            "arxiv_id_raw": arxiv["arxiv_id_raw"],
            "authors": authors,
            "abstract": abstract,
            "sections": sections,
            "sentences": sentences,
            "references": references,
            "language": language,
            "has_text": has_text,
            "scanned_suspected": not has_text,
            "figure_or_table_sentences": figure_sentences,
            "tei_max_page": max(pages) if pages else None,
            "tei_pages": sorted(set(pages)),
        }

    def select_sections(
        self,
        sections: list[dict[str, Any]],
        mode: str,
        *,
        keywords: list[str] | None = None,
        exclude: list[str] | None = None,
        min_selected_sentences: int = 20,
        abstract: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        keywords = keywords or DEFAULT_KEY_KEYWORDS
        exclude = exclude or DEFAULT_KEY_EXCLUDE
        selected = self._apply_selection(sections, mode, keywords, exclude)
        selected_count = sum(
            len([item for item in section["sentences"] if item.get("element_type") != "table"])
            for section in selected
            if section["included"]
        )
        fallback = False
        fallback_reason = None
        applied = mode
        if mode == "key_sections" and (not (abstract or "").strip() or selected_count < min_selected_sentences):
            fallback = True
            fallback_reason = (
                "abstract_empty" if not (abstract or "").strip() else "below_min_selected_sentences"
            )
            applied = "full_text"
            selected = self._apply_selection(sections, "full_text", keywords, exclude)
            for section in selected:
                if section["included"]:
                    section["reason"] = f"selection_fallback:{fallback_reason}"
        return selected, {
            "selection_fallback": fallback,
            "selection_fallback_reason": fallback_reason,
            "section_mode_applied": applied,
            "n_sentences_selected": sum(
                len([item for item in section["sentences"] if item.get("element_type") != "table"])
                for section in selected
                if section["included"]
            ),
        }

    def _apply_selection(
        self,
        sections: list[dict[str, Any]],
        mode: str,
        keywords: list[str],
        exclude: list[str],
    ) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        appendix_started = False
        previous_include = False
        previous_reason = "aucune section precedente"
        for section in sections:
            title = section["title"] or ""
            if section["kind"] != "abstract" and is_appendix_heading(title):
                appendix_started = True
            if appendix_started:
                include, reason = False, "exclu : section d'annexe ou suivante, annexes aplaties par GROBID"
            elif section["kind"] != "abstract" and (
                is_pseudo_section_title(title) or section["kind"] in {"figure", "table"}
            ):
                include, reason = previous_include, f"sous-partie heritee de la section precedente ({previous_reason})"
            else:
                include, reason = self._decision(section, mode, keywords, exclude)
                previous_include, previous_reason = include, reason
            selected.append({**section, "included": include, "reason": reason})
        return selected

    def _decision(
        self,
        section: dict[str, Any],
        mode: str,
        keywords: list[str],
        exclude: list[str],
    ) -> tuple[bool, str]:
        kind = section["kind"]
        title = section["title"] or ""
        if kind == "abstract":
            return True, "abstract toujours retenu"
        if is_excluded_section(title, exclude) or self._is_reference_section(title):
            return False, "section exclue related work/references/acknowledgments/appendix"
        if mode == "full_text":
            return True, "full_text retient la section hors references"
        if mode == "abstract_only":
            return False, "abstract_only exclut les sections hors abstract"
        lowered = title.lower()
        matched = [keyword for keyword in keywords if keyword.lower() in lowered]
        if matched:
            return True, f"key_sections retient un titre contenant {matched[0]}"
        return False, "key_sections exclut un titre hors mots-cles"

    @staticmethod
    def _is_reference_section(title: str) -> bool:
        lowered = title.lower()
        return bool(re.search(r"\breferences?\b|\bbibliography\b", lowered))

    def _figure_or_table_sentences(self, root: ElementTree.Element) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        for node in root.iter():
            if _local(node.tag) not in {"figure", "table"}:
                continue
            head = _text(node.find("tei:head", TEI_NS)) or _text(node.find("tei:figDesc", TEI_NS)) or _local(node.tag)
            sources = [child for child in node.iter() if _local(child.tag) == "s"]
            if not sources:
                text = _text(node)
                if text:
                    found.append(
                        {
                            "text": text,
                            "section": head,
                            "page": _page_from_coords(node.get("coords")),
                            "kind": _local(node.tag),
                        }
                    )
                continue
            for source in sources:
                text = _text(source)
                if text:
                    found.append(
                        {
                            "text": text,
                            "section": head,
                            "page": _page_from_coords(source.get("coords") or node.get("coords")),
                            "kind": _local(node.tag),
                        }
                    )
        return found

    def _sections(
        self, root: ElementTree.Element, abstract_node: ElementTree.Element | None
    ) -> list[dict[str, Any]]:
        sections: list[dict[str, Any]] = []
        if abstract_node is not None:
            sections.append(self._section("abstract", "abstract", abstract_node, 0))
        body = root.find("tei:text/tei:body", TEI_NS)
        if body is not None:
            index = 1
            divs = [node for node in body.iter() if _local(node.tag) == "div"]
            if not divs:
                sections.append(self._section("body", "body", body, index, nested=False))
            for div in divs:
                head = _text(div.find("tei:head", TEI_NS)) or f"section-{index}"
                sections.append(self._section("body", head, div, index, nested=True))
                index += 1
            captions = set()
            tables = set()
            seen_texts = {
                item["text"]
                for section in sections
                for item in section["sentences"]
            }
            for node in [child for child in list(body) if _local(child.tag) in {"figure", "table"}]:
                kind = _local(node.tag)
                if kind == "figure":
                    head = _text(node.find("tei:head", TEI_NS)) or _text(node.find("tei:figDesc", TEI_NS)) or f"figure-{index}"
                else:
                    head = _text(node.find("tei:head", TEI_NS)) or f"table-{index}"
                section = self._section(kind, head, node, index, nested=False)
                kept_sentences = []
                rank = 0
                for item in section["sentences"]:
                    if kind == "table" or item["element_type"] == "table":
                        item["element_type"] = "table"
                        tables.add(item["text"])
                    else:
                        item["element_type"] = "caption"
                        captions.add(item["text"])
                    if item["text"] in seen_texts:
                        continue
                    item["rank"] = rank
                    kept_sentences.append(item)
                    seen_texts.add(item["text"])
                    rank += 1
                section["sentences"] = kept_sentences
                sections.append(section)
                index += 1
            for section in sections:
                for item in section["sentences"]:
                    if item["text"] in tables:
                        item["element_type"] = "table"
                    elif item["text"] in captions:
                        item["element_type"] = "caption"
        return sections

    def _section(
        self,
        kind: str,
        title: str,
        node: ElementTree.Element,
        index: int,
        nested: bool = False,
    ) -> dict[str, Any]:
        sentences = []
        rank = 0
        sources = self._sentence_sources(node, nested=nested, section_kind=kind)
        for source, element_type in sources:
            text = _text(source)
            if not text:
                continue
            sentences.append(
                {
                    "text": text,
                    "section": title,
                    "page": _page_from_coords(source.get("coords")),
                    "rank": rank,
                    "section_index": index,
                    "element_type": element_type,
                }
            )
            rank += 1
        return {"kind": kind, "title": title, "index": index, "sentences": sentences}

    def _sentence_sources(
        self, node: ElementTree.Element, nested: bool, section_kind: str
    ) -> list[tuple[ElementTree.Element, str]]:
        owned = list(self._owned_nodes(node, skip_nested_divs=nested))
        sentence_nodes = [child for child in owned if _local(child.tag) == "s"]
        sources = sentence_nodes or [child for child in owned if _local(child.tag) in {"p", "ab"}]
        seen = {id(item) for item in sources}
        parent_map = self._parent_map(node)
        for child in owned:
            local = _local(child.tag)
            if local == "table" and id(child) not in seen:
                sources.append(child)
                seen.add(id(child))
            if local == "figDesc" and id(child) not in seen:
                if not any(_local(desc.tag) == "s" for desc in child.iter()):
                    sources.append(child)
                    seen.add(id(child))
        classified: list[tuple[ElementTree.Element, str]] = []
        for source in sources:
            classified.append((source, self._element_type(source, node, section_kind)))
        return classified

    def _element_type(
        self, source: ElementTree.Element, section_node: ElementTree.Element, section_kind: str
    ) -> str:
        if section_kind == "abstract":
            return "abstract"
        if section_kind == "table":
            return "table"
        if section_kind == "figure" and _local(source.tag) != "table":
            current = source
            parent_map = self._parent_map(section_node)
            in_table = _local(source.tag) == "table"
            while current is not None and current is not section_node and not in_table:
                current = parent_map.get(current)
                if current is not None and _local(current.tag) == "table":
                    in_table = True
            return "table" if in_table else "caption"
        current: ElementTree.Element | None = source
        ancestors: list[str] = [_local(source.tag)]
        parent_map = self._parent_map(section_node)
        while current is not None and current is not section_node:
            current = parent_map.get(current)
            if current is not None:
                ancestors.append(_local(current.tag))
        if "table" in ancestors or _local(source.tag) == "table":
            return "table"
        if "figure" in ancestors:
            return "caption"
        return "body"

    def _parent_map(self, root: ElementTree.Element) -> dict[ElementTree.Element, ElementTree.Element]:
        mapping: dict[ElementTree.Element, ElementTree.Element] = {}
        for parent in root.iter():
            for child in list(parent):
                mapping[child] = parent
        return mapping

    def _owned_nodes(
        self, node: ElementTree.Element, skip_nested_divs: bool
    ) -> list[ElementTree.Element]:
        owned: list[ElementTree.Element] = []
        for child in list(node):
            if skip_nested_divs and _local(child.tag) == "div":
                continue
            owned.append(child)
            owned.extend(self._owned_nodes(child, skip_nested_divs=skip_nested_divs))
        return owned

    def _language(self, text: str) -> str | None:
        if not text.strip():
            return None
        try:
            ranked = detect_langs(text)
        except LangDetectException:
            return None
        return ranked[0].lang if ranked else None


def sentence_identifier(section_title: str, rank: int, section_index: int | None = None) -> str:
    """Identifiant déterministe dérivé de la section et du rang."""

    prefix = f"{section_index}-" if section_index is not None else ""
    return safe_record_component(f"{prefix}{section_title}-{rank}")
