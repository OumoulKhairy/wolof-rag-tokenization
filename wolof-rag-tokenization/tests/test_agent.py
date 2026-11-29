import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent_rag


def test_parse_action():
    s = agent_rag.parse_step("Thought: ok\nAction: TokenizeWolofWord\nAction Input: xale")
    assert s == {"type": "action", "tool": "TokenizeWolofWord", "input": "xale"}


def test_parse_final():
    s = agent_rag.parse_step("Thought: fini\nFinal Answer: Deux unités.")
    assert s["type"] == "final" and s["answer"] == "Deux unités."


def test_parse_invalid():
    assert agent_rag.parse_step("bla bla")["type"] == "invalid"


def test_analyze_sentence_flags_determiners():
    out = agent_rag.analyze_sentence("xale yi")
    assert "yi (déterminant ?)" in out and out.startswith("xale")


def test_run_agent_records_real_contexts(monkeypatch):
    replies = iter([
        "Thought: cherchons\nAction: SearchWolofKnowledgeBase\nAction Input: pluriel",
        "Thought: ok\nFinal Answer: avec yi",
    ])
    monkeypatch.setattr(agent_rag, "chat", lambda *a, **k: (next(replies), 0.0))
    monkeypatch.setattr(
        agent_rag, "retrieve", lambda *a, **k: [{"text": "chunk réel", "source": "g.pdf"}]
    )
    out = agent_rag.run_agent("q", "m", vectorstore=object())
    assert out["finished"] and out["answer"] == "avec yi"
    assert out["contexts"] == ["chunk réel"]
