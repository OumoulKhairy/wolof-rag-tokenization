"""Agent ReAct minimal (boucle écrite à la main, sans AgentExecutor).

Pourquoi : `AgentExecutor` / `create_react_agent` ont disparu de langchain 1.x ; cette boucle
n'a aucune dépendance fragile et enregistre les contextes RÉELLEMENT récupérés (utile pour
l'évaluation).

Outils :
  SearchWolofKnowledgeBase : recherche dans la base vectorielle
  TokenizeWolofWord        : montre comment le tokenizer du modèle d'embeddings découpe un mot
  AnalyzeWolofSentence     : découpage simple (heuristique) en mots + déterminants

Usage : python agent_rag.py "Segmente « xale yi » et explique" [--model mistral]
"""
from __future__ import annotations

import argparse
import re
from functools import lru_cache
from typing import Callable

import config
from common import chat, load_vectorstore, retrieve

# Déterminants courants (liste indicative, à vérifier dans une grammaire).
DETERMINANTS = {"bi", "gi", "ji", "ki", "li", "mi", "si", "wi", "yi", "ñi"}

REACT_PROMPT = """Tu es un assistant spécialiste de la langue wolof. Tu disposes des outils :
{tools}

Utilise STRICTEMENT ce format :
Thought: ta réflexion
Action: <nom d'un outil>
Action Input: <entrée de l'outil>
(puis tu t'arrêtes ; l'Observation te sera fournie)
...
Thought: j'ai assez d'informations
Final Answer: ta réponse en français

Si les outils ne suffisent pas, dis-le dans la réponse finale plutôt que d'inventer."""


@lru_cache(maxsize=1)
def _tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(config.EMBED_MODEL)


def tokenize_word(word: str) -> str:
    word = word.strip().strip("«»\"' ")
    pieces = _tokenizer().tokenize(word)
    return f"{word} -> {len(pieces)} sous-mot(s) : {pieces}"


def analyze_sentence(sentence: str) -> str:
    """Heuristique : sépare les mots et signale ceux qui sont des déterminants connus."""
    words = re.findall(r"[\wñŋéóàëãÑŊ'-]+", sentence, flags=re.UNICODE)
    parts = [f"{w} (déterminant ?)" if w.lower() in DETERMINANTS else w for w in words]
    return " | ".join(parts) if parts else "phrase vide"


def parse_step(text: str) -> dict:
    """Analyse une sortie du LLM. Retourne {type: final|action|invalid, ...}."""
    final = re.search(r"Final Answer:\s*(.*)", text, flags=re.DOTALL)
    action = re.search(r"Action:\s*(.+?)\s*\n\s*Action Input:\s*(.+)", text, flags=re.DOTALL)
    # Une action prime si elle apparaît avant la réponse finale.
    if action and (not final or action.start() < final.start()):
        return {
            "type": "action",
            "tool": action.group(1).strip(),
            "input": action.group(2).strip().split("\n")[0].strip(),
        }
    if final:
        return {"type": "final", "answer": final.group(1).strip()}
    return {"type": "invalid", "raw": text}


def run_agent(question: str, model: str | None = None, max_steps: int = 5, vectorstore=None) -> dict:
    """Retourne {answer, contexts (réellement récupérés), steps, finished}."""
    model = model or config.BEST_MODEL
    contexts: list[str] = []
    steps: list[dict] = []

    def search(query: str) -> str:
        nonlocal vectorstore
        vectorstore = vectorstore or load_vectorstore()
        found = retrieve(vectorstore, query, k=3, mmr=True)
        contexts.extend(c["text"] for c in found)
        return "\n".join(f"[{c['source']}] {c['text']}" for c in found) or "Aucun résultat."

    tools: dict[str, tuple[str, Callable[[str], str]]] = {
        "SearchWolofKnowledgeBase": ("cherche dans les documents sur le wolof", search),
        "TokenizeWolofWord": ("découpe un mot en sous-mots (tokenizer)", tokenize_word),
        "AnalyzeWolofSentence": ("découpe une phrase en mots / déterminants", analyze_sentence),
    }
    tool_desc = "\n".join(f"- {n} : {d}" for n, (d, _) in tools.items())
    messages = [
        {"role": "system", "content": REACT_PROMPT.format(tools=tool_desc)},
        {"role": "user", "content": f"Question : {question}"},
    ]

    for _ in range(max_steps):
        text, _lat = chat(model, messages, stop=["Observation:"])
        step = parse_step(text)
        steps.append({"llm": text, **step})
        if step["type"] == "final":
            return {"answer": step["answer"], "contexts": contexts, "steps": steps, "finished": True}
        if step["type"] == "invalid":
            messages += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": "Format invalide. Utilise Action/Action Input ou Final Answer."},
            ]
            continue
        tool = tools.get(step["tool"])
        try:
            observation = tool[1](step["input"]) if tool else f"Outil inconnu : {step['tool']}"
        except Exception as exc:  # l'outil ne doit pas faire planter la boucle
            observation = f"Erreur de l'outil : {exc}"
        steps[-1]["observation"] = observation
        messages += [
            {"role": "assistant", "content": text},
            {"role": "user", "content": f"Observation: {observation}"},
        ]
    return {
        "answer": "Pas de réponse finale (limite d'étapes atteinte).",
        "contexts": contexts,
        "steps": steps,
        "finished": False,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--model", default=config.BEST_MODEL)
    args = ap.parse_args()
    out = run_agent(args.question, args.model)
    for s in out["steps"]:
        print(s["llm"], "\n  ->", s.get("observation", ""), "\n")
    print("RÉPONSE :", out["answer"])
