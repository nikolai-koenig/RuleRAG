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
import colorsys
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

MODULE_RE = re.compile(r"GE[RT/]*8000[-/ ]?([A-Z]{1,4}\d{0,2}[a-z]?)", re.IGNORECASE)
ISSUE_RE = re.compile(r"\bIss(?:ue)?[-\s]+(\d+)\b", re.IGNORECASE)
PART_RE = re.compile(r"^(?P<code>.+?)\s+issue\s+(?P<issue>[\d.]+)$", re.IGNORECASE)
PAGE_FURNITURE_RE = re.compile(r"\d{1,4}|\d{2}/\d{2}")
CLAUSE_NO_RE = re.compile(r"\d{1,2}(?:\.\d{1,2}){1,2}")

# Real tables never contain headings or margin "responsible" labels.
NOT_IN_TABLES = {"section_no", "section_title", "sub_no", "resp_margin", "resp_list"}
TABLE_FONT = "TABLE"  # marks a synthetic span holding an extracted table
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
    part: int = 1  # set when a long section is split into chunks for retrieval
    parts: int = 1

    @property
    def citation(self) -> str:
        return f"{self.module} {self.clause}"

    @property
    def label(self) -> str:
        return self.citation + (f" ({self.part}/{self.parts})" if self.parts > 1 else "")


def _is_grey(color: int) -> bool:
    r, g, b = (color >> 16) & 255, (color >> 8) & 255, color & 255
    return max(r, g, b) - min(r, g, b) <= 16 and r >= 0x70


def _is_running_header(s: Span) -> bool:
    """Small grey "Uncontrolled when printed / Supersedes ..." line on every page."""
    return s.size <= 6.5 or (s.size <= 8.0 and _is_grey(s.color))


def colour_family(color: int) -> str:
    """Group the Rule Book's colours: modules use slightly different shades
    (cyan 10bbbe vs teal 008997, black 000000 vs 231f20, ...)."""
    r, g, b = (color >> 16) & 255, (color >> 8) & 255, color & 255
    hi, lo = max(r, g, b), min(r, g, b)
    if hi - lo <= 24:
        return "white" if lo >= 0xF0 else "black" if hi <= 0x40 else "grey"
    hue = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)[0] * 360
    return "green" if 90 <= hue < 165 else "accent"


def classify(s: Span) -> str:
    t = s.text.strip()
    if not t:
        return "space"
    if s.font == TABLE_FONT:
        return "table"
    heavy = "Black" in s.font  # Arial-Black: headings
    fam = colour_family(s.color)
    if t == "•":
        return "bullet"
    if s.font.startswith("BrutalType") or _is_running_header(s):
        return "skip"
    if s.size >= 36 and fam in ("accent", "white") and t.isdigit():
        return "section_no"  # big number; white-on-colour in the RS52x handbooks
    if fam == "white":
        # Section title on a coloured banner (RS52x); other white text is page furniture.
        return "section_title" if heavy and 14 <= s.size < 36 else "skip"
    if fam == "accent" and s.size >= 14:
        return "skip"  # contents numbers, "You will need this module..."
    if heavy and s.size >= 13.5:
        return "section_title"
    if heavy and s.size >= 11 and (fam == "accent" or CLAUSE_NO_RE.fullmatch(t)):
        return "sub_no"
    if heavy and s.size >= 11:
        return "sub_title"
    if fam == "green":
        if "Italic" in s.font and "Bold" not in s.font:
            return "skip"  # "The person responsible:"
        return "resp_list" if "Italic" in s.font else "resp_margin"
    if fam == "accent" and "Bold" in s.font and PAGE_FURNITURE_RE.fullmatch(t):
        return "skip"
    if s.color == BLUE:
        return "diagram"
    return "body"


def _is_bold_heading_line(line: list[Span]) -> bool:
    """A body line set entirely in bold black, e.g. "a) A confirmed track defect"."""
    body = [s for s in line if s.text.strip() and classify(s) == "body"]
    return bool(body) and all(
        ("Bold" in s.font or "Black" in s.font)
        and "Italic" not in s.font
        and colour_family(s.color) == "black"
        for s in body
    )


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
    first_page: int = 1,
) -> list[Section]:
    """pages[i] is a list of text lines on page first_page + i; each line is a list of spans."""
    sections: list[Section] = []
    cur: _Unit | None = None
    section_no: str | None = None
    section_title: list[str] = []
    section_resp: list[str] = []
    started = False
    new_para = True
    pending_bullet = False
    last_body: tuple[int, float, float, bool] | None = None  # (page, y, x1, ends in space)
    last_resp: tuple[int, float, bool] | None = None  # (page, y, ended with comma)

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

    for page_no, lines in enumerate(pages, start=first_page):
        if is_contents_page(lines):
            continue
        ordered = sorted(lines, key=lambda ln: (round(ln[0].y0), ln[0].x0) if ln else (0, 0))
        for line in ordered:
            heading_line = _is_bold_heading_line(line)
            if heading_line:
                new_para = True
            for s in line:
                kind = classify(s)
                t = s.text.strip()
                if kind == "section_no":
                    if t == section_no:
                        continue  # banner repeated on every page of the section (RS52x)
                    close()
                    started, section_no, section_title, section_resp = True, t, [], []
                    continue
                if not started or kind in ("skip", "space"):
                    continue

                if kind == "section_title":
                    if t not in section_title and not t.isdigit():  # skip repeated banner text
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
                            and not last_resp[2]
                            and last_resp[0] == page_no
                            and 0 < s.y0 - last_resp[1] < 12
                        )
                        add_resp(t.rstrip(","), page_no, s.y0, cont)
                        last_resp = (page_no, s.y0, t.endswith(","))
                elif kind == "bullet":
                    pending_bullet = True
                elif kind == "table":
                    if cur is None:
                        cur = _Unit(section_no or "?", [], page_no, page_no)
                    cur.paras.extend(s.text.split("\n"))
                    cur.page_end = page_no
                    new_para, pending_bullet = True, False
                    last_body = (page_no, s.y1, s.x1, False)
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
            if heading_line:
                new_para = True  # the text after a bold heading starts a new paragraph
    close()
    return sections


def _join_cell_lines(cell: str | None) -> str:
    """Join the lines inside a table cell.

    A line starting with a capital letter is usually a new item
    ("Express passenger train / Nominated postal train"), so it gets "; ".
    Anything else is a wrapped line and joins with a space.
    """
    out = ""
    for line in (ln.strip() for ln in (cell or "").split("\n")):
        if not line:
            continue
        if not out:
            out = line
        elif out.endswith("-"):
            out += line
        elif line[0].isupper() and not out.endswith((",", "(", "/")):
            out += "; " + line
        else:
            out += " " + line
    return out


def format_table(rows: list[list[str | None]]) -> list[str]:
    """Table rows -> one self-contained line per row: "Header: value | Header: value"."""
    rows = [[_join_cell_lines(c) for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if len(rows) < 2 or max(len(r) for r in rows) < 2:
        return []  # single cell or single row: a box, not a table
    header, body = rows[0], []
    for r in rows[1:]:
        if body and not r[0] and any(r[1:]):  # wrapped continuation of the row above
            body[-1] = [_join_cell_lines(f"{a}\n{b}") if b else a for a, b in zip(body[-1], r)]
        else:
            body.append(r)
    names = [h or f"Column {i + 1}" for i, h in enumerate(header)]
    return [" | ".join(f"{n}: {v}" for n, v in zip(names, r) if v) for r in body]


def _inside(sp: Span, box: tuple[float, float, float, float], pad: float = 1.0) -> bool:
    cx, cy = (sp.x0 + sp.x1) / 2, (sp.y0 + sp.y1) / 2
    return box[0] - pad <= cx <= box[2] + pad and box[1] - pad <= cy <= box[3] + pad


def read_pdf(
    path: Path, tables: bool = True, raw_pages: set[int] | frozenset[int] = frozenset()
) -> list[list[list[Span]]]:
    """Text lines (lists of spans) per page. Tables are replaced by one TABLE span,
    except on raw_pages (1-based), which keep their spans as they are."""
    import pymupdf

    pages = []
    with pymupdf.open(path) as doc:
        for page_no, page in enumerate(doc, start=1):
            lines = []
            for block in page.get_text("dict")["blocks"]:
                for ln in block.get("lines", []):
                    spans = [
                        Span(sp["text"], sp["font"], sp["size"], sp["color"], *sp["bbox"])
                        for sp in ln["spans"]
                    ]
                    if spans:
                        lines.append(spans)
            if tables and page_no not in raw_pages:
                lines = _replace_tables(page, lines)
            pages.append(lines)
    return pages


def _replace_tables(page, lines: list[list[Span]]) -> list[list[Span]]:
    for table in page.find_tables().tables:
        rows = format_table(table.extract())
        if not rows:
            continue
        box = tuple(table.bbox)
        inside = [sp for ln in lines for sp in ln if _inside(sp, box)]
        if any(classify(sp) in NOT_IN_TABLES for sp in inside):
            continue  # a page of rules + margin labels mistaken for a table
        lines = [kept for ln in lines if (kept := [sp for sp in ln if not _inside(sp, box)])]
        lines.append([Span("\n".join(rows), TABLE_FONT, 9.0, 0, *box)])
    return lines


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


@dataclass
class Part:
    """One module inside a combined manual, e.g. TW1 issue 23 on pages 649-760."""

    module: str
    issue: str
    first_page: int
    last_page: int


def find_parts(toc: list[list], n_pages: int) -> list[Part]:
    """Modules in a combined manual, from top-level bookmarks like "TW1 issue 23".

    Returns [] for a single-module PDF (fewer than two such bookmarks).
    """
    level1 = [(title, page) for level, title, page, *_ in toc if level == 1]
    parts = []
    for i, (title, page) in enumerate(level1):
        m = PART_RE.match(title.strip())
        if not m:
            continue  # cover, contents page, back cover
        last = level1[i + 1][1] - 1 if i + 1 < len(level1) else n_pages
        parts.append(Part(m["code"].strip().replace(" ", "-"), m["issue"], page, last))
    return parts if len(parts) >= 2 else []


def read_toc(path: Path) -> tuple[list[list], int]:
    """The PDF's bookmarks and its page count."""
    import pymupdf

    with pymupdf.open(path) as doc:
        return doc.get_toc(), doc.page_count


def parse_pdf(path: Path, tables: bool = True) -> list[Section]:
    from rulerag.reference import SPECIAL_PARSERS  # imports this module

    parts = find_parts(*read_toc(path))
    raw = {
        page
        for part in parts
        if part.module in SPECIAL_PARSERS
        for page in range(part.first_page, part.last_page + 1)
    }
    pages = read_pdf(path, tables=tables, raw_pages=raw)
    if parts:  # combined manual: parse each module's pages separately
        sections: list[Section] = []
        for part in parts:
            parse_part = SPECIAL_PARSERS.get(part.module, parse_spans)
            sections += parse_part(
                pages[part.first_page - 1 : part.last_page],
                module=part.module,
                source_file=path.name,
                issue=part.issue,
                first_page=part.first_page,
            )
        return sections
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
    ap.add_argument("--no-tables", action="store_true", help="skip table detection (faster)")
    args = ap.parse_args(argv)

    pdfs = sorted(args.input.glob("*.pdf")) if args.input.is_dir() else [args.input]
    if not pdfs:
        print(f"No PDFs found in {args.input}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with args.output.open("w", encoding="utf-8") as out:
        for pdf in pdfs:
            sections = parse_pdf(pdf, tables=not args.no_tables)
            for s in sections:
                out.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
            total += len(sections)
            print(f"{pdf.name}: {len(sections)} sections")
    print(f"Wrote {total} sections to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
