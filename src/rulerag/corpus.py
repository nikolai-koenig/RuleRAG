"""Load parsed sections, split long ones into chunks, and turn them into text for retrieval."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

from rulerag.parse import Section

DEFAULT_SECTIONS = Path("data/processed/sections.jsonl")
DEFAULT_CHUNK_WORDS = 180  # bge-small reads ~512 tokens; leave room for the heading

SENTENCE_END_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z•(])")
BULLET = "• "


def load_sections(path: Path = DEFAULT_SECTIONS) -> list[Section]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Put Rule Book PDFs in data/raw/ and run `rulerag-parse data/raw/`."
        )
    with path.open(encoding="utf-8") as f:
        return [Section(**json.loads(line)) for line in f if line.strip()]


def document_text(s: Section) -> str:
    """The text we index: module and heading path give context the clause lacks."""
    context = " > ".join([f"Module {s.module}", *s.heading_path])
    return f"{context}\n{s.text}"


def _words(text: str) -> int:
    return len(text.split())


def _split_long_paragraph(p: str, max_words: int) -> list[str]:
    """Split one over-long paragraph at sentence ends, or failing that, by words."""
    pieces, cur = [], ""
    for sent in SENTENCE_END_RE.split(p):
        if cur and _words(cur) + _words(sent) > max_words:
            pieces.append(cur)
            cur = ""
        cur = f"{cur} {sent}".strip()
    pieces.append(cur)
    out = []
    for piece in pieces:  # a single sentence longer than max_words
        words = piece.split()
        out += [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]
    return out


def chunk_section(s: Section, max_words: int = DEFAULT_CHUNK_WORDS) -> list[Section]:
    """Split a long section into chunks of about max_words, at paragraph boundaries.

    Every chunk keeps the section's citation. A chunk that starts inside a
    bullet list is prefixed with the list's lead-in line ("You must make sure
    that the following doors are locked."), so it still makes sense alone.
    """
    if _words(s.text) <= max_words:
        return [s]
    paras: list[str] = []
    for p in s.text.split("\n"):
        paras += _split_long_paragraph(p, max_words) if _words(p) > max_words else [p]

    chunks: list[list[str]] = [[]]
    size, lead = 0, None
    for p in paras:
        w = _words(p)
        if chunks[-1] and size + w > max_words:
            chunks.append([])
            size = 0
            if p.startswith(BULLET) and lead:
                chunks[-1].append(f"{lead} [continued]")
                size = _words(lead)
        chunks[-1].append(p)
        size += w
        if not p.startswith(BULLET):
            lead = p
    n = len(chunks)
    return [replace(s, text="\n".join(c), part=i, parts=n) for i, c in enumerate(chunks, start=1)]


def chunk_sections(sections: list[Section], max_words: int = DEFAULT_CHUNK_WORDS) -> list[Section]:
    return [c for s in sections for c in chunk_section(s, max_words)]
