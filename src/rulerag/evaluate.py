"""Retrieval metrics against the hand-written evaluation set."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from rulerag.retrieve import Retriever


@dataclass
class Question:
    id: str
    question: str
    answer: str
    citations: list[str]
    category: str = ""
    difficulty: str = ""


def load_questions(path: Path) -> list[Question]:
    with path.open(encoding="utf-8") as f:
        return [Question(**json.loads(line)) for line in f if line.strip()]


def matches(retrieved: str, relevant: str) -> bool:
    """'TW1 4.2.1' counts as finding 'TW1 4.2' (it is part of that clause)."""
    return retrieved == relevant or retrieved.startswith(relevant + ".")


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Fraction of the relevant clauses found in the top k."""
    top = retrieved[:k]
    found = sum(any(matches(r, rel) for r in top) for rel in relevant)
    return found / len(relevant)


def reciprocal_rank(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    for rank, r in enumerate(retrieved, start=1):
        if any(matches(r, rel) for rel in relevant):
            return 1.0 / rank
    return 0.0


def evaluate_retriever(
    retriever: Retriever, questions: Sequence[Question], ks: Sequence[int] = (1, 3, 5, 10)
) -> dict[str, float]:
    """Mean recall@k and MRR over questions that have citations.

    Unanswerable questions (no citations) are skipped here; they matter for
    generation, where the model should say it can't find an answer.
    """
    answerable = [q for q in questions if q.citations]
    if not answerable:
        raise ValueError("No questions with citations to evaluate.")
    depth = max(ks)
    totals = {f"recall@{k}": 0.0 for k in ks} | {"mrr": 0.0}
    for q in answerable:
        # Chunks of one section count once: rank distinct clauses, not chunks.
        hits = retriever.search(q.question, depth * 4)
        cited = list(dict.fromkeys(h.section.citation for h in hits))[:depth]
        for k in ks:
            totals[f"recall@{k}"] += recall_at_k(cited, q.citations, k)
        totals["mrr"] += reciprocal_rank(cited, q.citations)
    n = len(answerable)
    return {name: v / n for name, v in totals.items()} | {"n": n}
