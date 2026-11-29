"""Fonctions partagées : appel Ollama, embeddings, base vectorielle, JSON."""
from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import config


def chat(
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.1,
    stop: list[str] | None = None,
) -> tuple[str, float]:
    """Appelle un modèle Ollama. Retourne (texte, latence en secondes). Lève en cas d'erreur."""
    import ollama

    client = ollama.Client(host=config.OLLAMA_HOST)
    options: dict[str, Any] = {"temperature": temperature}
    if stop:
        options["stop"] = stop
    start = time.perf_counter()
    response = client.chat(model=model, messages=messages, options=options)
    latency = round(time.perf_counter() - start, 2)
    return response["message"]["content"].strip(), latency


@lru_cache(maxsize=1)
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=config.EMBED_MODEL, model_kwargs={"device": "cpu"})


def load_vectorstore():
    """Ouvre la base ChromaDB créée par ingest.py."""
    from langchain_chroma import Chroma

    if not config.CHROMA_DIR.exists():
        raise FileNotFoundError(
            f"Base vectorielle introuvable ({config.CHROMA_DIR}). Lancez d'abord : python ingest.py"
        )
    return Chroma(persist_directory=str(config.CHROMA_DIR), embedding_function=get_embeddings())


def retrieve(vectorstore, query: str, k: int = 3, mmr: bool = False) -> list[dict[str, str]]:
    """Retourne les k chunks les plus pertinents sous la forme [{text, source}, ...]."""
    if mmr:
        docs = vectorstore.max_marginal_relevance_search(query, k=k, fetch_k=max(10, 2 * k))
    else:
        docs = vectorstore.similarity_search(query, k=k)
    return [
        {"text": d.page_content, "source": str(d.metadata.get("source", "inconnu"))} for d in docs
    ]


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
