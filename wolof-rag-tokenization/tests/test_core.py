import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dataset_eval
import metrics
import make_tables


def test_keyword_recall_accents_and_whole_words():
    assert metrics.keyword_recall("Le déterminant yi marque le pluriel", ["yi", "determinant"]) == 1.0
    assert metrics.keyword_recall("rien", ["yi"]) == 0.0
    assert metrics.keyword_recall("yield", ["yi"]) == 0.0  # mot entier uniquement
    assert metrics.keyword_recall("x", []) is None


def test_cosine():
    assert metrics.cosine([1, 0], [1, 0]) == 1.0
    assert metrics.cosine([1, 0], [0, 1]) == 0.0
    assert metrics.cosine([0, 0], [1, 1]) == 0.0


def test_embedding_similarity_injected():
    fake = lambda texts: [[1.0, 0.0], [1.0, 0.0]]
    assert metrics.embedding_similarity(fake, "a", "b") == 1.0


def test_mean_ignores_none():
    assert metrics.mean([1.0, None, 3.0]) == 2.0
    assert metrics.mean([None]) is None


def test_dataset_valid_and_flagged():
    assert dataset_eval.validate() == []
    assert dataset_eval.unverified_count() == len(dataset_eval.evaluation_dataset)
    assert dataset_eval.validate([{"question": "q"}])


def test_table():
    t = make_tables.build_table([{"mode": "llm", "model": "m", "n": 5, "keyword_recall": 0.5}])
    assert "0.50" in t and "—" in t
