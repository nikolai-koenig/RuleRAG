"""Answer generation: retrieved clauses + a local LLM (Ollama) -> cited answer.

The model is told to answer only from the retrieved clauses and to cite each
point as [MODULE CLAUSE]. Afterwards we check every citation against what was
actually retrieved, so citations the model made up are flagged.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from rulerag.retrieve import Hit, Retriever

DEFAULT_LLM = "qwen3:8b"
DEFAULT_HOST = "http://localhost:11434"
NOT_FOUND = "I can't find this in the Rule Book modules I have loaded."

SYSTEM_PROMPT = f"""\
You are RuleRAG, a study aid that answers questions about the GB Main Line Railway \
Rulebook for train drivers and other railway staff.

Rules:
- Answer ONLY from the Rule Book clauses provided. Do not use outside knowledge.
- Cite every point with the clause it comes from, in square brackets, exactly as \
given, e.g. [TW1 2.1], [Glossary PoSA] or [RS524 UN1017]. Use one citation per bracket.
- For "what is ..." questions, give the Glossary definition when there is one.
- If the clauses do not answer the question, reply exactly: "{NOT_FOUND}" \
and do not guess.
- Be concise and practical: give the steps in order. Keep "must" and "must not" \
as strong as the Rule Book states them.
- Say who is responsible when the clause says so (e.g. driver, guard, signaller).
- Use British English."""

CITATION_GROUP_RE = re.compile(r"\[([^\[\]]+)\]")
# Module codes: TW1, SP, PoSA, RS521, T3-ERTMS ...; clauses: 4, 4.2, 4.2.1, or UN1017 (RS524)
CITATION_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)\s+(UN\s?\d{4}|\d{1,2}(?:\.\d{1,2}){0,2})\b"
)
# Glossary entries are cited by term: [Glossary PoSA], [Glossary Possession Limit Board (PLB)]
GLOSSARY_RE = re.compile(r"^\s*Glossary\s*[:\-–]?\s+(?P<term>.+?)\s*$")


class LLM(Protocol):
    name: str

    def stream(self, messages: list[dict]) -> Iterator[str]: ...


class OllamaLLM:
    """Minimal client for Ollama's /api/chat (standard library only)."""

    def __init__(
        self,
        model: str = DEFAULT_LLM,
        host: str = DEFAULT_HOST,
        temperature: float = 0.1,
        num_ctx: int = 8192,
        timeout: float = 300,
    ):
        self.name = model
        self.host = host.rstrip("/")
        self.options = {"temperature": temperature, "num_ctx": num_ctx}
        self.timeout = timeout

    def stream(self, messages: list[dict]) -> Iterator[str]:
        body = json.dumps(
            {
                "model": self.name,
                "messages": messages,
                "stream": True,
                "think": False,  # qwen3 etc.: skip the hidden reasoning trace
                "options": self.options,
            }
        ).encode()
        req = urllib.request.Request(
            f"{self.host}/api/chat", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for line in resp:
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if "error" in chunk:
                        raise RuntimeError(f"Ollama: {chunk['error']}")
                    yield chunk.get("message", {}).get("content", "")
                    if chunk.get("done"):
                        break
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise RuntimeError(f"Ollama returned {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Can't reach Ollama at {self.host}. Is it running? (`ollama serve`)"
            ) from exc


def group_by_clause(hits: Sequence[Hit]) -> list[list[Hit]]:
    """Group chunks of the same clause, in rank order of each clause's best chunk."""
    groups: dict[str, list[Hit]] = {}
    for h in hits:
        groups.setdefault(h.section.citation, []).append(h)
    return [sorted(g, key=lambda h: h.section.part) for g in groups.values()]


def format_context(hits: Sequence[Hit]) -> str:
    blocks = []
    for group in group_by_clause(hits):
        s = group[0].section
        lines = [f"[{s.citation}] {' > '.join(s.heading_path)}"]
        if s.responsible:
            lines.append(f"Responsible: {', '.join(s.responsible)}")
        prev_part = None
        for h in group:
            if prev_part is not None and h.section.part != prev_part + 1:
                lines.append("[...]")  # a part of the clause in between wasn't retrieved
            lines.append(h.section.text)
            prev_part = h.section.part
        blocks.append("\n".join(lines))
    return "\n\n---\n\n".join(blocks)


def build_messages(question: str, hits: Sequence[Hit]) -> list[dict]:
    user = (
        f"Rule Book clauses:\n\n{format_context(hits)}\n\n---\n\n"
        f"Question: {question}\n\nAnswer using only the clauses above, with citations."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def extract_citations(text: str) -> list[str]:
    """Citations in order of first appearance, e.g. ['TW1 2.1', 'RS524 UN1017', 'Glossary PoSA']."""
    found: list[str] = []
    for group in CITATION_GROUP_RE.findall(text):
        for piece in re.split(r";|,\s*(?=Glossary\b)", group):
            m = GLOSSARY_RE.match(piece)
            if m:
                cites = [f"Glossary {m['term']}"]
            else:
                cites = [f"{mod} {cl.replace(' ', '')}" for mod, cl in CITATION_RE.findall(piece)]
            found += [c for c in cites if c not in found]
    return found


def _norm(citation: str) -> str:
    return " ".join(citation.lower().split())


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit]
    citations: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)  # cited but not retrieved

    @property
    def declined(self) -> bool:
        return NOT_FOUND.lower().rstrip(".") in self.text.lower()


def check_citations(text: str, hits: Sequence[Hit]) -> tuple[list[str], list[str]]:
    retrieved = {_norm(h.section.citation) for h in hits}
    cited = extract_citations(text)
    return cited, [c for c in cited if _norm(c) not in retrieved]


def answer(
    question: str,
    retriever: Retriever,
    llm: LLM,
    k: int = 5,
    on_token=None,
) -> Answer:
    hits = retriever.search(question, k)
    parts = []
    for token in llm.stream(build_messages(question, hits)):
        parts.append(token)
        if on_token:
            on_token(token)
    text = "".join(parts).strip()
    cited, unsupported = check_citations(text, hits)
    return Answer(question, text, hits, cited, unsupported)
