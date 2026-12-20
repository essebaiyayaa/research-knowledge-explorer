"""Chargement de la clé OpenAlex sans jamais l'exposer."""

from __future__ import annotations

import os
import re
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from dotenv import load_dotenv


_API_KEY_QUERY = re.compile(r"([?&]api_key=)[^&]*", re.IGNORECASE)


def load_openalex_key(env_path: Path | None = None) -> str | None:
    """Lit OPENALEX_API_KEY depuis l'environnement, après chargement de `.env`."""

    if env_path is not None:
        load_dotenv(env_path)
    else:
        load_dotenv()
    value = os.getenv("OPENALEX_API_KEY")
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def mask_secret_text(text: str) -> str:
    """Masque api_key= et un éventuel jeton Bearer dans une chaîne."""

    masked = _API_KEY_QUERY.sub(r"\1***", text)
    return re.sub(r"(Authorization:\s*Bearer\s+)\S+", r"\1***", masked, flags=re.IGNORECASE)


def url_without_secret(url: str) -> str:
    """Retire api_key de l'URL et masque toute trace restante."""

    parts = urlsplit(url)
    query = [(key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True) if key.lower() != "api_key"]
    cleaned = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))
    return mask_secret_text(cleaned)
