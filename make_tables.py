"""Génère un tableau Markdown à partir des vrais résultats de results/*.json.

Usage : python make_tables.py   -> écrit results/tableau.md (à coller dans le README)
"""
from __future__ import annotations

import json
import sys

import config

COLS = ["mode", "model", "n", "n_errors", "keyword_recall", "ref_similarity",
        "faithfulness", "answer_relevancy", "context_precision", "latency_s"]


def fmt(v) -> str:
    if v is None:
        return "—"
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def build_table(summaries: list[dict]) -> str:
    lines = ["| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
    for s in sorted(summaries, key=lambda s: (s["mode"], s["model"])):
        lines.append("| " + " | ".join(fmt(s.get(c)) for c in COLS) + " |")
    return "\n".join(lines)


def main() -> int:
    files = sorted(config.RESULTS_DIR.glob("*.json"))
    if not files:
        print("Aucun résultat dans results/. Lancez d'abord evaluate_llms.py.", file=sys.stderr)
        return 1
    summaries = [json.loads(f.read_text(encoding="utf-8"))["summary"] for f in files]
    table = build_table(summaries)
    (config.RESULTS_DIR / "tableau.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
