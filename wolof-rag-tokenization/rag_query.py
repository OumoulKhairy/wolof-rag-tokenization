"""RAG simple : récupération (MMR) + génération avec un LLM local Ollama.

Usage : python rag_query.py "Comment se forme le pluriel en wolof ?" [--model mistral] [--k 3]
"""
from __future__ import annotations

import argparse

import config
from common import chat, load_vectorstore, retrieve

RAG_TEMPLATE = (
    "Réponds à la question en t'appuyant UNIQUEMENT sur le contexte ci-dessous. "
    "Si le contexte ne contient pas la réponse, dis-le.\n\n"
    "Contexte :\n{context}\n\nQuestion : {question}"
)


def build_prompt(question: str, contexts: list[dict[str, str]]) -> str:
    context = "\n\n".join(f"[{c['source']}] {c['text']}" for c in contexts)
    return RAG_TEMPLATE.format(context=context, question=question)


def answer(question: str, model: str | None = None, k: int = 3, vectorstore=None) -> dict:
    """Retourne {answer, contexts (réellement récupérés), sources, latency}."""
    model = model or config.BEST_MODEL
    vectorstore = vectorstore or load_vectorstore()
    contexts = retrieve(vectorstore, question, k=k, mmr=True)
    text, latency = chat(
        model,
        [
            {"role": "system", "content": config.SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, contexts)},
        ],
    )
    return {
        "answer": text,
        "contexts": [c["text"] for c in contexts],
        "sources": sorted({c["source"] for c in contexts}),
        "latency": latency,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--model", default=config.BEST_MODEL)
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()
    out = answer(args.question, args.model, args.k)
    print(out["answer"])
    print("\nSources :", ", ".join(out["sources"]) or "—")
