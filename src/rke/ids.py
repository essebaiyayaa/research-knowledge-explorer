"""Construction d'identifiants stables et globalement uniques."""

from __future__ import annotations

import hashlib
import re


_UNSAFE_ID_COMPONENT = re.compile(r"[/#]")
_SLUG_PART = re.compile(r"[^a-z0-9]+")
_SIMPLE_ID_COMPONENT = re.compile(r"^[A-Za-z0-9._-]+$")


def _require_safe_component(name: str, value: str) -> str:
    if not value:
        raise ValueError(f"{name} ne peut pas être vide.")
    if _UNSAFE_ID_COMPONENT.search(value):
        raise ValueError(f"{name} ne peut contenir ni '/' ni '#'.")
    return value


def safe_source_id(value: str) -> str:
    """Transforme une source arbitraire en composant d'identifiant sûr.

    Les DOI, noms de fichiers et autres valeurs contenant `/` ou `#` sont
    normalisés en slug suivi d'un préfixe SHA-256 court afin d'éviter les
    collisions visibles entre sources différentes.
    """

    if not value:
        raise ValueError("La valeur source ne peut pas être vide.")
    slug = _SLUG_PART.sub("-", value.lower()).strip("-") or "source"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
    return f"{slug[:48]}-{digest}"


def safe_record_component(value: str) -> str:
    """Conserve une composante simple ou la rend sûre de façon déterministe."""

    if not value:
        raise ValueError("La composante source ne peut pas être vide.")
    return value if _SIMPLE_ID_COMPONENT.fullmatch(value) else safe_source_id(value)


def build_example_id(corpus: str, split: str, doc_id: str, sentence_id: str) -> str:
    """Construit ``corpus/split/doc_id/sentence_id``."""

    return "/".join(
        (
            _require_safe_component("corpus", corpus),
            _require_safe_component("split", split),
            _require_safe_component("doc_id", safe_record_component(doc_id)),
            _require_safe_component("sentence_id", safe_record_component(sentence_id)),
        )
    )


def _require_index(kind: str, index: int) -> int:
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError(f"{kind} doit être un entier supérieur ou égal à zéro.")
    return index


def build_entity_id(
    corpus: str, split: str, doc_id: str, sentence_id: str, index: int
) -> str:
    """Construit ``<example_id>#e<index>``."""

    return f"{build_example_id(corpus, split, doc_id, sentence_id)}#e{_require_index('index', index)}"


def build_relation_id(
    corpus: str, split: str, doc_id: str, sentence_id: str, index: int
) -> str:
    """Construit ``<example_id>#r<index>``."""

    return f"{build_example_id(corpus, split, doc_id, sentence_id)}#r{_require_index('index', index)}"


def build_pair_id(
    corpus: str,
    split: str,
    doc_id: str,
    sentence_id: str,
    head_index: int,
    tail_index: int,
) -> str:
    """Construit un identifiant déterministe de paire ordonnée.

    La paire garde les indices des deux entités dans la phrase afin que
    ``(A, B)`` et ``(B, A)`` aient nécessairement des identifiants distincts.
    """

    head = _require_index("head_index", head_index)
    tail = _require_index("tail_index", tail_index)
    if head == tail:
        raise ValueError("Une paire doit contenir deux entités distinctes.")
    return f"{build_example_id(corpus, split, doc_id, sentence_id)}#p{head}-{tail}"
