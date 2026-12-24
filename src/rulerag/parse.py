"""Parse Rule Book PDFs into citable sections.

Usage:
    rulerag-parse data/raw/ -o data/processed/sections.jsonl

The Rule Book is laid out the same way in every module, so we read the PDF's
fonts and colours rather than guessing from the text:

    section number   large cyan number (52pt) at the top of the page
    section title    Arial-Black 14pt
    subsection       cyan Arial-Black 11.5pt number ("4.2") + black title
    rule text        ArialMT 9pt
    responsible      green text (margin labels, "The person responsible: ...")
    bullets          cyan "•"
    page furniture   grey 6pt header, white tab text, cyan page number / date

One output line per subsection (e.g. TW1 4.2), or per section when a section
has no subsections. Cover, conventions and contents pages are skipped.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

MODULE_RE = re.compile(r"GE[RT/]*8000[-/ ]?([A-Z]{1,4}\d{0,2}[a-z]?)", re.IGNORECASE)
ISSUE_RE = re.compile(r"\bIss(?:ue)?[-\s]+(\d+)\b", re.IGNORECASE)
PAGE_FURNITURE_RE = re.compile(r"\d{1,3}|\d{2}/\d{2}")

CYAN = 0x10BBBE
GREEN = 0x0BB14B
WHITE = 0xFFFFFF
BLUE = 0x0000FF

PARAGRAPH_GAP = 14.0  # body lines are ~10.8pt apart; paragraphs ~19pt
SAME_LINE = 2.5


@dataclass
class Span:
    text: str
    font: str
    size: float
    color: int
    x0: float
    y0: float
    x1: float
    y1: float = 0.0


@dataclass
class Section:
    module: str
    clause: str
    heading_path: list[str]
    text: str
    page_start: int
    page_end: int
    source_file: str = ""
    issue: str | None = None
    responsible: list[str] = field(default_factory=list)

    @property
    def citation(self) -> str:
        return f"{self.module} {self.clause}"


def classify(s: Span) -> str:
    t = s.text.strip()
    if not t:
        return "space"
    bold_black = "Black" in s.font
    if s.size <= 6.5 or s.color == WHITE or s.font.startswith("BrutalType"):
        return "skip"
    if s.color == CYAN and s.size >= 40:
        return "section_no"
    if s.color == CYAN and s.size >= 14:
        return "skip"  # contents numbers, "You will need this module..."
    if bold_black and s.size >= 13.5:
        return "section_title"
    if bold_black and s.size >= 11 and s.color == CYAN:
        return "sub_no"
    if bold_black and s.size >= 11:
        return "sub_title"
    if s.color == GREEN:
        if "Italic" in s.font and "Bold" not in s.font:
            return "skip"  # "The person responsible:"
        return "resp_list" if "Italic" in s.font else "resp_margin"
    if s.color == CYAN and t == "•":
        return "bullet"
    if s.color == CYAN and "Bold" in s.font and PAGE_FURNITURE_RE.fullmatch(t):
        return "skip"
    if s.color == BLUE:
        return "diagram"
    return "body"


def is_contents_page(lines: list[list[Span]]) -> bool:
    return any(
        s.color == WHITE and s.text.strip() == "Contents" for line in lines for s in line
    )


@dataclass
class _Unit:
    clause: str
    heading_path: list[str]
    page_start: int
    page_end: int
    title: list[str] = field(default_factory=list)
    paras: list[str] = field(default_factory=list)
    responsible: list[str] = field(default_factory=list)


def _join(a: str, b: str) -> str:
    if not a:
        return b
    if a.endswith((" ", "-")) or b.startswith(" "):
        return a + b
    return a + " " + b


def parse_spans(
    pages: list[list[list[Span]]],
    module: str,
    source_file: str = "",
    issue: str | None = None,
) -> list[Section]:
    """pages[i] is a list of text lines on page i + 1; each line is a list of spans."""
    sections: list[Section] = []
    cur: _Unit | None = None
    section_no: str | None = None
    section_title: list[str] = []
    section_resp: list[str] = []
    started = False
    new_para = True
    pending_bullet = False
    last_body: tuple[int, float, float, bool] | None = None  # (page, y, x1, ends in space)
    last_resp: tuple[int, float] | None = None

    def section_heading() -> str:
        return f"{section_no} {' '.join(section_title)}".strip()

    def close() -> None:
        nonlocal cur
        if cur and cur.paras:
            path = [section_heading()]
            if cur.title:
                path.append(f"{cur.clause} {' '.join(cur.title)}")
            sections.append(
                Section(
                    module=module,
                    clause=cur.clause,
                    heading_path=path,
                    text="\n".join(p.strip() for p in cur.paras if p.strip()),
                    page_start=cur.page_start,
                    page_end=cur.page_end,
                    source_file=source_file,
                    issue=issue,
                    responsible=list(dict.fromkeys(section_resp + cur.responsible)),
                )
            )
        cur = None

    def add_resp(text: str, page: int, y: float, continues: bool) -> None:
        target = cur.responsible if cur else section_resp
        if continues and target:
            target[-1] = f"{target[-1]} {text}"
        else:
            target.append(text)

    for page_no, lines in enumerate(pages, start=1):
        if is_contents_page(lines):
            continue
        ordered = sorted(lines, key=lambda ln: (round(ln[0].y0), ln[0].x0) if ln else (0, 0))
        for line in ordered:
            for s in line:
                kind = classify(s)
                t = s.text.strip()
                if kind == "section_no":
                    close()
                    started, section_no, section_title, section_resp = True, t, [], []
                    continue
                if not started or kind in ("skip", "space"):
                    continue

                if kind == "section_title":
                    section_title.append(t)
                elif kind == "sub_no":
                    close()
                    cur = _Unit(t, [], page_no, page_no)
                    new_para, pending_bullet = True, False
                elif kind == "sub_title" and cur is not None and not cur.paras:
                    cur.title.append(t)
                elif kind in ("resp_margin", "resp_list"):
                    if kind == "resp_list":
                        for part in t.split(","):
                            if part.strip():
                                add_resp(part.strip(), page_no, s.y0, False)
                        last_resp = None
                    else:
                        cont = (
                            last_resp is not None
                            and last_resp[0] == page_no
                            and 0 < s.y0 - last_resp[1] < 12
                        )
                        add_resp(t.rstrip(","), page_no, s.y0, cont)
                        last_resp = (page_no, s.y0)
                elif kind == "bullet":
                    pending_bullet = True
                else:  # body, diagram, or a sub-heading inside the text
                    if cur is None:
                        cur = _Unit(section_no or "?", [], page_no, page_no)
                    if kind == "diagram":
                        t = f"[{t}]"
                    same_line = (
                        last_body is not None
                        and last_body[0] == page_no
                        and abs(s.y0 - last_body[1]) < SAME_LINE
                    )
                    gap = (
                        last_body is not None
                        and last_body[0] == page_no
                        and s.y0 - last_body[1] > PARAGRAPH_GAP
                    )
                    page_break = last_body is not None and last_body[0] != page_no
                    prev = cur.paras[-1] if cur.paras else ""
                    if pending_bullet:
                        cur.paras.append(f"• {t}")
                        pending_bullet = False
                    elif (
                        new_para
                        or not cur.paras
                        or kind != "body"
                        or (gap and not same_line)
                        or (page_break and prev.rstrip().endswith((".", ":")))
                    ):
                        cur.paras.append(t)
                    elif same_line and s.x0 - last_body[2] < 1.0:
                        # Adjacent spans (e.g. a switch to italic): keep the PDF's own spacing.
                        space = " " if last_body[3] or s.text[:1].isspace() else ""
                        cur.paras[-1] = prev + space + t
                    else:
                        cur.paras[-1] = _join(prev, t)
                    new_para = False
                    cur.page_end = page_no
                    last_body = (page_no, s.y0, s.x1, s.text[-1:].isspace())
    close()
    return sections


def read_pdf(path: Path) -> list[list[list[Span]]]:
    import pymupdf

    pages = []
    with pymupdf.open(path) as doc:
        for page in doc:
            lines = []
            for block in page.get_text("dict")["blocks"]:
                for ln in block.get("lines", []):
                    spans = [
                        Span(sp["text"], sp["font"], sp["size"], sp["color"], *sp["bbox"])
                        for sp in ln["spans"]
                    ]
                    if spans:
                        lines.append(spans)
            pages.append(lines)
    return pages


def detect_module(path: Path, first_page_text: str = "") -> str:
    for text in (path.stem, first_page_text):
        m = MODULE_RE.search(text)
        if m:
            return m.group(1).upper()
    return path.stem


def detect_issue(path: Path, first_page_text: str = "") -> str | None:
    for text in (first_page_text, path.stem):
        m = ISSUE_RE.search(text)
        if m:
            return m.group(1)
    return None


def parse_pdf(path: Path) -> list[Section]:
    pages = read_pdf(path)
    first = " ".join(s.text for line in pages[0] for s in line) if pages else ""
    return parse_spans(
        pages,
        module=detect_module(path, first),
        source_file=path.name,
        issue=detect_issue(path, first),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", type=Path, help="A PDF, or a folder of PDFs")
    ap.add_argument("-o", "--output", type=Path, default=Path("data/processed/sections.jsonl"))
    args = ap.parse_args(argv)

    pdfs = sorted(args.input.glob("*.pdf")) if args.input.is_dir() else [args.input]
    if not pdfs:
        print(f"No PDFs found in {args.input}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with args.output.open("w", encoding="utf-8") as out:
        for pdf in pdfs:
            sections = parse_pdf(pdf)
            for s in sections:
                out.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
            total += len(sections)
            print(f"{pdf.name}: {len(sections)} sections")
    print(f"Wrote {total} sections to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
