"""Métriques déterministes (sans modèle juge) : couvrables par des tests unitaires."""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Callable, Iterable, Sequence


def _normalize(text: str) -> str:
    """Minuscules, sans accents (« déterminant » == « determinant »)."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def keyword_recall(text: str, keywords: Sequence[str]) -> float | None:
    """Part des mots-clés présents dans `text` (mots entiers). None si pas de mots-clés."""
    if not keywords:
        return None
    haystack = _normalize(text)
    hits = 0
    for kw in keywords:
        pattern = rf"(?<!\w){re.escape(_normalize(kw))}(?!\w)"
        if re.search(pattern, haystack):
            hits += 1
    return hits / len(keywords)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def embedding_similarity(
    embed_documents: Callable[[list[str]], list[list[float]]], answer: str, reference: str
) -> float:
    """Similarité cosinus entre la réponse et la référence (embeddings injectés)."""
    va, vb = embed_documents([answer, reference])
    return cosine(va, vb)


def mean(values: Iterable[float | None]) -> float | None:
    clean = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(clean) / len(clean) if clean else None
