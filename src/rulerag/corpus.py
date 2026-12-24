"""Load parsed sections and turn them into text for retrieval."""

from __future__ import annotations

import json
from pathlib import Path

from rulerag.parse import Section

DEFAULT_SECTIONS = Path("data/processed/sections.jsonl")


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
