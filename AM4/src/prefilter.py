from __future__ import annotations

import re

from .models import PreFilterDecision


_GENERIC_PRAISE = {
    "ok",
    "good",
    "nice",
    "awesome",
}

# Small starter list; extend as your data grows.
_NEGATIVE_KEYWORDS = {
    "cold",
    "lukewarm",
    "too salty",
    "salty",
    "bland",
    "burnt",
    "raw",
    "undercooked",
    "overcooked",
    "stale",
    "soggy",
    "greasy",
    "oily",
    "dry",
    "hard",
    "rubbery",
    "smelly",
    "dirty",
    "hair",
    "late",
    "rude",
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def has_negative_signal(text: str) -> bool:
    t = _normalize(text)
    return any(k in t for k in _NEGATIVE_KEYWORDS)


def prefilter(text: str) -> PreFilterDecision:
    t = _normalize(text)

    if len(t) < 10:
        return PreFilterDecision(keep=False, reason="too_short")

    if t in _GENERIC_PRAISE:
        return PreFilterDecision(keep=False, reason="generic_praise")

    return PreFilterDecision(keep=True)
