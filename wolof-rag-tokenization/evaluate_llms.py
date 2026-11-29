"""Évaluation de 3 configurations sur dataset_eval.py : LLM seul, RAG, Agent.

Métriques indépendantes d'un juge (toujours calculées) :
  - keyword_recall  : part des mots-clés attendus présents dans la réponse
  - ref_similarity  : similarité cosinus (embeddings) réponse <-> référence
Métriques RAGAS (option --ragas, juge LLM local ; fiabilité limitée si le juge ne comprend pas
le wolof) : faithfulness, answer_relevancy, context_precision — calculées avec les contextes
RÉELLEMENT récupérés, jamais avec la référence.

Usage :
  python evaluate_llms.py llm   [--models qwen2 llama3]      # LLM seuls, sans base
  python evaluate_llms.py rag   [--model mistral]            # nécessite ingest.py
  python evaluate_llms.py agent [--model mistral]
  python evaluate_llms.py rag --ragas
Les résultats vont dans results/<mode>_<modèle>.json (jamais écrasés par des valeurs inventées).
"""
from __future__ import annotations

import argparse
import sys

import config
import dataset_eval
from common import chat, get_embeddings, write_json
from metrics import embedding_similarity, keyword_recall, mean


def run_item(mode: str, model: str, item: dict, vectorstore=None) -> dict:
    q = item["question"]
    if mode == "llm":
        text, latency = chat(
            model,
            [{"role": "system", "content": config.SYSTEM_PROMPT}, {"role": "user", "content": q}],
        )
        return {"answer": text, "contexts": [], "latency": latency}
    if mode == "rag":
        import rag_query

        return rag_query.answer(q, model, vectorstore=vectorstore)
    import agent_rag

    out = agent_rag.run_agent(q, model, vectorstore=vectorstore)
    return {"answer": out["answer"], "contexts": out["contexts"], "latency": None}


def score(item: dict, out: dict) -> dict:
    emb = get_embeddings()
    return {
        "keyword_recall": keyword_recall(out["answer"], item["keywords"]),
        "ref_similarity": embedding_similarity(emb.embed_documents, out["answer"], item["reference"]),
    }


def ragas_scores(rows: list[dict]) -> dict:
    """Scores RAGAS moyens (juge Ollama local). Ignore les lignes sans contexte."""
    from datasets import Dataset
    from langchain_huggingface import HuggingFaceEmbeddings  # noqa: F401  (déjà installé)
    from langchain_ollama import ChatOllama
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    usable = [r for r in rows if r["contexts"]]
    if not usable:
        return {}
    ds = Dataset.from_dict(
        {
            "question": [r["question"] for r in usable],
            "answer": [r["answer"] for r in usable],
            "contexts": [r["contexts"] for r in usable],
            "ground_truth": [r["reference"] for r in usable],
        }
    )
    judge = LangchainLLMWrapper(ChatOllama(model=config.JUDGE_MODEL, base_url=config.OLLAMA_HOST))
    result = evaluate(
        ds,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=judge,
        embeddings=LangchainEmbeddingsWrapper(get_embeddings()),
    )
    df = result.to_pandas()
    return {m: float(df[m].mean()) for m in ("faithfulness", "answer_relevancy", "context_precision")}


def evaluate_one(mode: str, model: str, use_ragas: bool, vectorstore=None) -> dict:
    rows = []
    for item in dataset_eval.evaluation_dataset:
        try:
            out = run_item(mode, model, item, vectorstore)
            row = {**item, **out, **score(item, out), "error": None}
        except Exception as exc:  # un modèle absent ne doit pas tuer tout le run
            row = {**item, "answer": "", "contexts": [], "latency": None,
                   "keyword_recall": None, "ref_similarity": None, "error": str(exc)}
            print(f"  ! {model} / {item['question'][:40]}… : {exc}", file=sys.stderr)
        rows.append(row)
    summary = {
        "mode": mode,
        "model": model,
        "n": len(rows),
        "n_errors": sum(1 for r in rows if r["error"]),
        "n_unverified_references": dataset_eval.unverified_count(),
        "keyword_recall": mean(r["keyword_recall"] for r in rows),
        "ref_similarity": mean(r["ref_similarity"] for r in rows),
        "latency_s": mean(r["latency"] for r in rows),
    }
    if use_ragas:
        try:
            summary.update(ragas_scores(rows))
        except Exception as exc:
            summary["ragas_error"] = str(exc)
    write_json(config.RESULTS_DIR / f"{mode}_{model}.json", {"summary": summary, "rows": rows})
    print(summary)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["llm", "rag", "agent"])
    ap.add_argument("--models", nargs="+", help="mode llm : liste de modèles")
    ap.add_argument("--model", default=config.BEST_MODEL, help="modes rag/agent")
    ap.add_argument("--ragas", action="store_true")
    args = ap.parse_args()

    problems = dataset_eval.validate()
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    if dataset_eval.unverified_count():
        print(f"⚠ {dataset_eval.unverified_count()} référence(s) non vérifiée(s) : "
              "résultats indicatifs seulement.", file=sys.stderr)

    vectorstore = None
    if args.mode != "llm":
        from common import load_vectorstore

        vectorstore = load_vectorstore()
    models = (args.models or config.MODELS) if args.mode == "llm" else [args.model]
    for m in models:
        evaluate_one(args.mode, m, args.ragas, vectorstore)
    return 0


if __name__ == "__main__":
    sys.exit(main())
