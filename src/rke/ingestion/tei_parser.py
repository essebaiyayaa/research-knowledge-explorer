"""Parseur TEI GROBID vers les enregistrements du contrat."""

from __future__ import annotations

import re
from typing import Any
from xml.etree import ElementTree

from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

from rke.ids import safe_record_component


TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}
DetectorFactory.seed = 0
KEY_SECTION_PATTERN = re.compile(r"method|experiment|evaluation", re.IGNORECASE)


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
    return {"openalex_id": None, "doi": doi, "title": title or raw}


class TeiParser:
    """Extrait métadonnées, sections, phrases et références d'un TEI GROBID."""

    def parse(self, tei: str) -> dict[str, Any]:
        root = ElementTree.fromstring(tei)
        header = root.find("tei:teiHeader", TEI_NS)
        title = _text(root.find(".//tei:titleStmt/tei:title", TEI_NS)) or None
        doi = None
        arxiv_id = None
        idno_root = header if header is not None else root
        for idno in idno_root.findall(".//tei:idno", TEI_NS):
            kind = (idno.get("type") or "").lower()
            value = _text(idno)
            if kind == "doi" and value and doi is None:
                doi = value
            if kind in {"arxiv", "arxiv preprint"} and value and arxiv_id is None:
                arxiv_id = value
        authors = []
        author_root = header if header is not None else root
        for author in author_root.findall(".//tei:sourceDesc//tei:author", TEI_NS):
            name = _author_name(author)
            if name:
                authors.append(
                    {
                        "name": name,
                        "openalex_id": None,
                        "orcid": None,
                        "institutions": _institutions(author),
                    }
                )
        abstract_node = root.find(".//tei:profileDesc/tei:abstract", TEI_NS)
        abstract = _text(abstract_node) or None
        sections = self._sections(root, abstract_node)
        sentences = [sentence for section in sections for sentence in section["sentences"]]
        references = [_reference(bibl) for bibl in root.findall(".//tei:listBibl/tei:biblStruct", TEI_NS)]
        language = self._language(abstract or " ".join(item["text"] for item in sentences[:8]))
        has_text = bool(abstract) or bool(sentences)
        return {
            "title": title,
            "doi": doi,
            "arxiv_id": arxiv_id,
            "authors": authors,
            "abstract": abstract,
            "sections": sections,
            "sentences": sentences,
            "references": references,
            "language": language,
            "has_text": has_text,
            "scanned_suspected": not has_text,
        }

    def select_sections(self, sections: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
        selected = []
        for section in sections:
            include, reason = self._decision(section, mode)
            selected.append({**section, "included": include, "reason": reason})
        return selected

    def _decision(self, section: dict[str, Any], mode: str) -> tuple[bool, str]:
        kind = section["kind"]
        title = section["title"] or ""
        if mode == "full_text":
            return True, "full_text retient toutes les sections"
        if kind == "abstract":
            return True, "abstract toujours retenu"
        if mode == "abstract_only":
            return False, "abstract_only exclut les sections hors abstract"
        if KEY_SECTION_PATTERN.search(title):
            return True, "key_sections retient un titre method/experiment/evaluation"
        return False, "key_sections exclut un titre hors method/experiment/evaluation"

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
        sources = self._sentence_sources(node, nested=nested)
        for source in sources:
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
                }
            )
            rank += 1
        return {"kind": kind, "title": title, "index": index, "sentences": sentences}

    def _sentence_sources(
        self, node: ElementTree.Element, nested: bool
    ) -> list[ElementTree.Element]:
        owned = list(self._owned_nodes(node, skip_nested_divs=nested))
        sentence_nodes = [child for child in owned if _local(child.tag) == "s"]
        if sentence_nodes:
            return sentence_nodes
        return [child for child in owned if _local(child.tag) in {"p", "ab"}]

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
