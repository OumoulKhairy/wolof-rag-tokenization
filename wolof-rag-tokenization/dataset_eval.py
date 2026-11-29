"""Jeu d'évaluation (questions / réponses de référence sur la grammaire wolof).

ATTENTION : ces références n'ont PAS été vérifiées par un locuteur ou dans une grammaire
(`verified: False`). Avant de publier des résultats :
  1. vérifiez chaque référence dans une source (renseignez `source`, avec la page) ;
  2. passez `verified` à True ;
  3. étendez le jeu (visez 30 questions ou plus ; avec 5, aucune conclusion statistique).

`keywords` : termes qu'une bonne réponse doit contenir (utilisés par une métrique qui ne
dépend d'aucun modèle juge).
"""
from __future__ import annotations

REQUIRED_FIELDS = ("question", "reference", "keywords", "verified", "source")

evaluation_dataset: list[dict] = [
    {
        "question": "Comment se forme le pluriel en wolof ?",
        "reference": (
            "En wolof, le pluriel est généralement marqué par le déterminant qui suit le nom "
            "(par exemple « xale bi » devient « xale yi »), et non par un suffixe collé au nom."
        ),
        "keywords": ["yi", "déterminant"],
        "verified": False,
        "source": "À renseigner (grammaire, page)",
    },
    {
        "question": "Qu'est-ce qu'un déterminant de classe en wolof ?",
        "reference": (
            "En wolof, les déterminants (bi, gi, ji, ki, li, mi, si, wi…) suivent le nom et "
            "s'accordent avec sa classe nominale, signalée par la consonne initiale. "
            "Ils jouent un rôle proche de celui des articles en français."
        ),
        "keywords": ["classe", "nom"],
        "verified": False,
        "source": "À renseigner (grammaire, page)",
    },
    {
        "question": "Comment fonctionne la conjugaison verbale en wolof ?",
        "reference": (
            "La conjugaison wolof repose sur des marques de conjugaison qui expriment l'aspect "
            "et la focalisation (ce qui est mis en relief dans la phrase). Le temps passé est "
            "marqué par le suffixe -oon (-woon après voyelle)."
        ),
        "keywords": ["aspect", "focalisation"],
        "verified": False,
        "source": "À renseigner (grammaire, page)",
    },
    {
        "question": "Quels sont les tons en wolof ?",
        "reference": (
            "Le wolof n'est pas une langue à tons lexicaux comme certaines autres langues "
            "africaines."
        ),
        "keywords": ["ton"],
        "verified": False,
        "source": "À renseigner (grammaire, page)",
    },
    {
        "question": "Comment segmenter l'expression « xale yi » en wolof ?",
        "reference": (
            "« xale yi » se décompose en deux unités : le nom « xale » (enfant) et le "
            "déterminant pluriel « yi »."
        ),
        "keywords": ["xale", "yi"],
        "verified": False,
        "source": "À renseigner (grammaire, page)",
    },
]


def validate(dataset: list[dict] | None = None) -> list[str]:
    """Retourne la liste des problèmes de format (vide si tout est correct)."""
    problems = []
    for i, item in enumerate(dataset if dataset is not None else evaluation_dataset):
        missing = [f for f in REQUIRED_FIELDS if f not in item]
        if missing:
            problems.append(f"item {i} : champs manquants {missing}")
        elif not item["question"].strip() or not item["reference"].strip():
            problems.append(f"item {i} : question ou référence vide")
    return problems


def unverified_count() -> int:
    return sum(1 for it in evaluation_dataset if not it.get("verified"))
