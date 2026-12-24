"""Retrieval and metric tests on made-up sections, with a fake encoder (no model download)."""

import hashlib

import numpy as np
import pytest

from rulerag.evaluate import Question, evaluate_retriever, matches, recall_at_k, reciprocal_rank
from rulerag.parse import Section
from rulerag.retrieve import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    build_retriever,
    tokenize,
)


def sec(module, clause, text, heading="1 Example"):
    return Section(module, clause, [heading], text, 1, 1)


SECTIONS = [
    sec("XX1", "1.1", "Before passing a signal at danger you must get permission from the signaller."),
    sec("XX1", "1.2", "If the telephone does not work, use another means of contacting the signaller."),
    sec("XX2", "2.1", "When the train is stopped by an emergency brake application, secure the train."),
    sec("XX2", "2.2", "Report any animals on the line to the signaller immediately."),
]


class FakeEncoder:
    """Hashed bag of words: deterministic stand-in for a real embedding model."""

    name = "fake"
    dim = 256

    def __init__(self):
        self.calls = 0

    def _vec(self, text):
        v = np.zeros(self.dim)
        for t in tokenize(text):
            v[int(hashlib.md5(t.encode()).hexdigest(), 16) % self.dim] += 1
        return v / (np.linalg.norm(v) or 1)

    def encode_documents(self, texts):
        self.calls += 1
        return np.stack([self._vec(t) for t in texts])

    def encode_queries(self, texts):
        return np.stack([self._vec(t) for t in texts])


def test_tokenize_keeps_rule_words():
    assert tokenize("You must NOT pass the signal.") == ["you", "must", "not", "pass", "signal"]


def test_bm25_finds_relevant_clause():
    hits = BM25Retriever(SECTIONS).search("animals on the line", k=2)
    assert hits[0].section.citation == "XX2 2.2"
    assert [h.rank for h in hits] == [1, 2]


def test_dense_and_hybrid_find_relevant_clause():
    dense = DenseRetriever(SECTIONS, FakeEncoder())
    assert dense.search("emergency brake application", k=1)[0].section.citation == "XX2 2.1"

    hybrid = HybridRetriever([BM25Retriever(SECTIONS), dense])
    hits = hybrid.search("telephone does not work", k=3)
    assert hits[0].section.citation == "XX1 1.2"
    assert len({id(h.section) for h in hits}) == len(hits)


def test_dense_cache_reused(tmp_path):
    enc = FakeEncoder()
    a = DenseRetriever(SECTIONS, enc, cache_dir=tmp_path)
    b = DenseRetriever(SECTIONS, enc, cache_dir=tmp_path)
    assert enc.calls == 1
    np.testing.assert_allclose(a.embeddings, b.embeddings)


def test_build_retriever_rejects_unknown():
    with pytest.raises(ValueError):
        build_retriever("magic", SECTIONS)


def test_metrics():
    assert matches("TW1 4.2.1", "TW1 4.2")
    assert not matches("TW1 4.21", "TW1 4.2")
    retrieved = ["A 1", "B 2", "C 3"]
    assert recall_at_k(retrieved, ["B 2", "Z 9"], 1) == 0.0
    assert recall_at_k(retrieved, ["B 2", "Z 9"], 3) == 0.5
    assert reciprocal_rank(retrieved, ["C 3"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(retrieved, ["Z 9"]) == 0.0


def test_evaluate_retriever_skips_unanswerable():
    qs = [
        Question("q1", "animals on the line", "", ["XX2 2.2"]),
        Question("q2", "something not covered", "", []),
    ]
    r = evaluate_retriever(BM25Retriever(SECTIONS), qs, ks=(1, 3))
    assert r["n"] == 1 and r["recall@1"] == 1.0 and r["mrr"] == 1.0
