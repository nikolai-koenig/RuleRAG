"""Retrievers: BM25 (keyword), dense (embeddings) and hybrid (reciprocal rank fusion).

All retrievers share one interface: search(query, k) -> list[Hit].
GlossaryLookup wraps any of them so "what's a PoSA?" always gets the Glossary entry.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from rulerag.corpus import DEFAULT_CHUNK_WORDS, chunk_sections, document_text
from rulerag.parse import Section

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# bge models retrieve better when queries (not documents) carry this instruction.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

TOKEN_RE = re.compile(r"[a-z0-9]+")
# Deliberately small: "not", "must", "until" etc. matter in rules.
STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "which", "with"]
)


@dataclass
class Hit:
    section: Section
    score: float
    rank: int  # 1-based


class Retriever(Protocol):
    def search(self, query: str, k: int = 5) -> list[Hit]: ...


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def _top_k(sections: Sequence[Section], scores: np.ndarray, k: int) -> list[Hit]:
    k = min(k, len(sections))
    idx = np.argsort(-scores, kind="stable")[:k]
    return [Hit(sections[i], float(scores[i]), r) for r, i in enumerate(idx, start=1)]


class BM25Retriever:
    name = "bm25"

    def __init__(self, sections: Sequence[Section]):
        from rank_bm25 import BM25Okapi

        self.sections = list(sections)
        self.bm25 = BM25Okapi([tokenize(document_text(s)) for s in self.sections])

    def search(self, query: str, k: int = 5) -> list[Hit]:
        scores = np.asarray(self.bm25.get_scores(tokenize(query)))
        return _top_k(self.sections, scores, k)


class Encoder(Protocol):
    name: str

    def encode_documents(self, texts: list[str]) -> np.ndarray: ...
    def encode_queries(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEncoder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        try:
            # Use the cached copy without contacting the Hugging Face Hub.
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except OSError:
            # First run: not cached yet, so download it.
            self.model = SentenceTransformer(model_name)
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=len(texts) > 64
        )

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.query_prefix + t for t in texts])


class DenseRetriever:
    """Cosine similarity over normalised embeddings.

    The corpus is a few thousand clauses, so brute-force numpy search takes
    milliseconds and a vector database isn't needed.
    """

    name = "dense"

    def __init__(
        self, sections: Sequence[Section], encoder: Encoder, cache_dir: Path | None = None
    ):
        self.sections = list(sections)
        self.encoder = encoder
        texts = [document_text(s) for s in self.sections]
        self.embeddings = self._load_or_encode(texts, cache_dir)

    def _load_or_encode(self, texts: list[str], cache_dir: Path | None) -> np.ndarray:
        if cache_dir is None:
            return self.encoder.encode_documents(texts)
        h = hashlib.sha256(self.encoder.name.encode())
        for t in texts:
            h.update(t.encode())
            h.update(b"\0")
        path = cache_dir / f"dense-{h.hexdigest()[:16]}.npy"
        if path.exists():
            return np.load(path)
        emb = self.encoder.encode_documents(texts)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
        return emb

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = self.encoder.encode_queries([query])[0]
        return _top_k(self.sections, self.embeddings @ q, k)


class HybridRetriever:
    """Reciprocal rank fusion: score = sum over retrievers of 1 / (k_rrf + rank).

    RRF uses only ranks, so BM25 and cosine scores don't need calibrating.
    All retrievers must be built from the same sections list.
    """

    name = "hybrid"

    def __init__(self, retrievers: Sequence[Retriever], k_rrf: int = 60, depth: int = 50):
        self.retrievers = list(retrievers)
        self.k_rrf = k_rrf
        self.depth = depth

    def search(self, query: str, k: int = 5) -> list[Hit]:
        fused: dict[int, float] = {}
        by_id: dict[int, Section] = {}
        for r in self.retrievers:
            for hit in r.search(query, self.depth):
                key = id(hit.section)
                by_id[key] = hit.section
                fused[key] = fused.get(key, 0.0) + 1.0 / (self.k_rrf + hit.rank)
        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [Hit(by_id[key], score, r) for r, (key, score) in enumerate(ranked, start=1)]


# "What's a PoSA?", "what does TPWS stand for", "meaning of overlap", "define token" ...
DEFINITION_RE = re.compile(
    r"^\s*(what\s*'?\s*s|what (is|are|was|does)|define|definition|meaning)\b"
    r"|\bmean(s|ing)?\b|\bstands? for\b|\bdefinition\b"
)
ABBREVIATION_RE = re.compile(r"\(([A-Z][A-Za-z0-9-]*[A-Z])\)")  # "(PLB)", "(T-COD)"
ARTICLES = frozenset(["a", "an", "the"])


def _phrase(text: str) -> str:
    return " ".join(TOKEN_RE.findall(text.lower()))


class GlossaryLookup:
    """Put the Glossary entry first when a question asks what a term means.

    Keyword and embedding search can rank a short definition below the many
    clauses that use the term (the PoSA module says "PoSA" everywhere), so
    definition questions that name a Glossary term get its entry added on top.
    """

    def __init__(self, base: Retriever, sections: Sequence[Section], max_terms: int = 2):
        self.base = base
        self.name = getattr(base, "name", "")
        self.max_terms = max_terms
        names: list[tuple[str, Section]] = []
        for s in sections:
            if s.module != "Glossary" or s.part != 1:
                continue
            forms = {_phrase(s.clause), _phrase(re.sub(r"\(.*?\)", " ", s.clause))}
            forms |= {_phrase(a) for a in ABBREVIATION_RE.findall(s.clause)}
            names += [(f, s) for f in forms if f]
        self.names = sorted(names, key=lambda n: -len(n[0]))  # longest match first

    def lookup(self, query: str) -> list[Section]:
        words = _phrase(query).split()
        bare = " ".join(w for w in words if w not in ARTICLES)
        if not DEFINITION_RE.search(query.lower()) and bare not in {n for n, _ in self.names}:
            return []
        padded = f" {' '.join(words)} "
        found: list[Section] = []
        for name, s in self.names:
            if s in found:
                continue
            if f" {name} " in padded or f" {name}s " in padded:
                found.append(s)
                padded = padded.replace(f" {name} ", " ").replace(f" {name}s ", " ")
            if len(found) == self.max_terms:
                break
        return found

    def search(self, query: str, k: int = 5) -> list[Hit]:
        """The base retriever's top k, with matching Glossary entries moved or added first."""
        hits = self.base.search(query, k)
        found = self.lookup(query)
        if not found:
            return hits
        cited = {s.citation for s in found}
        top = hits[0].score if hits else 1.0
        scores = {h.section.citation: h.score for h in hits}
        first = [Hit(s, scores.get(s.citation, top), 0) for s in found]
        ranked = first + [h for h in hits if h.section.citation not in cited]
        return [Hit(h.section, h.score, r) for r, h in enumerate(ranked, start=1)]


METHODS = ("bm25", "dense", "hybrid")


def build_retriever(
    method: str,
    sections: Sequence[Section],
    model_name: str = DEFAULT_MODEL,
    cache_dir: Path | None = Path("indexes"),
    encoder: Encoder | None = None,
    chunk_words: int | None = DEFAULT_CHUNK_WORDS,
    glossary: bool = True,
) -> Retriever:
    """chunk_words: split sections longer than this into chunks (None or 0: don't split).
    glossary: answer definition questions with the Glossary entry first (GlossaryLookup)."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {METHODS}")
    sections = chunk_sections(list(sections), chunk_words) if chunk_words else list(sections)
    retriever: Retriever
    if method == "bm25":
        retriever = BM25Retriever(sections)
    else:
        encoder = encoder or SentenceTransformerEncoder(model_name)
        dense = DenseRetriever(sections, encoder, cache_dir)
        retriever = dense if method == "dense" else HybridRetriever([BM25Retriever(sections), dense])
    if glossary and any(s.module == "Glossary" for s in sections):
        retriever = GlossaryLookup(retriever, sections)
    return retriever
