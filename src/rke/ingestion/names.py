"""Normalisation déterministe des noms d'entités scientifiques."""

from __future__ import annotations

import re
import unicodedata


LEADING_DETERMINERS = {"the", "this", "our", "a", "an"}
TRAILING_GENERICS = {"model", "method", "approach", "algorithm"}
DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")
EDGE_PUNCT = re.compile(r"^[\s\"'`(\[{<]+|[\s\"'`)\]}>.,;:]+$")
LETTER_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def _strip_unmatched_edges(text: str) -> str:
    value = text.strip()
    changed = True
    while value and changed:
        changed = False
        stripped = EDGE_PUNCT.sub("", value).strip()
        if stripped != value:
            value = stripped
            changed = True
        if value.count("(") > value.count(")") and "(" in value:
            value = value[: value.rfind("(")].strip()
            changed = True
        if value.count(")") > value.count("(") and value.endswith(")"):
            value = value[:-1].strip()
            changed = True
    return value


def _singularize(token: str) -> str:
    if len(token) <= 3 or token.endswith("ss"):
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ses") or token.endswith("xes") or token.endswith("zes"):
        return token[:-2]
    if token.endswith("s"):
        return token[:-1]
    return token


def normalize_entity_name(name: str, aliases: dict[str, str] | None = None) -> str:
    """Normalise un nom pour la comparaison, sans modifier la forme affichée.

    Règles : NFKC, tirets Unicode, casse, espaces, déterminants en tête,
    ponctuation ou parenthèse non fermée en bord, pluriel simple,
    suffixe générique final sous contraintes, alias versionnés seulement.
    """

    text = unicodedata.normalize("NFKC", name or "")
    text = text.translate(DASHES)
    text = re.sub(r"\s+", " ", text).strip()
    text = _strip_unmatched_edges(text)
    text = text.casefold()
    tokens = [token for token in text.split(" ") if token]
    while tokens and tokens[0] in LEADING_DETERMINERS:
        tokens = tokens[1:]
    tokens = [_singularize(token) for token in tokens]
    if len(tokens) >= 3 and tokens[-1] in TRAILING_GENERICS:
        remainder = tokens[:-1]
        if len(remainder) >= 2 and len(" ".join(remainder)) >= 4:
            tokens = remainder
    normalized = " ".join(tokens)
    if aliases and normalized in aliases:
        return aliases[normalized]
    return normalized


def mention_quality_tokens(text: str, tokens: list[str] | None = None) -> list[str]:
    if tokens:
        return [token for token in tokens if token]
    return [token for token in (text or "").split() if token]


def is_garbled_text(
    text: str,
    tokens: list[str] | None = None,
    *,
    single_char_ratio: float = 0.60,
    min_tokens: int = 4,
    min_word_letters: int = 3,
) -> bool:
    """Marque une mention illisible. Les seuils ne sont pas réglés sur un test annoté.

    Règle 1 : au moins `min_tokens` tokens et au moins `single_char_ratio` de
    tokens d'un seul caractère. Règle 2 : aucun mot de `min_word_letters`
    lettres ou plus. Une mention d'un seul token, par exemple `ID`, n'est pas
    écartée par la règle 2.
    """

    toks = mention_quality_tokens(text, tokens)
    if len(toks) >= min_tokens:
        single = sum(1 for token in toks if len(token) == 1)
        if single / len(toks) >= single_char_ratio:
            return True
    words = LETTER_WORD.findall(unicodedata.normalize("NFKC", text or ""))
    has_long_word = any(len(word) >= min_word_letters for word in words)
    if not has_long_word and len(toks) >= 2:
        return True
    return False
