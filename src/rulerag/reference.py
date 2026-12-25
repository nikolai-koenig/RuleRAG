"""Parsers for the manual's two reference parts, which aren't laid out as clauses.

RS524, List of Dangerous Goods: one long table (UN number, substance, class,
subsidiary hazards, packing group) over ~70 pages. Each UN number becomes its
own section, cited as [RS524 UN1017], so "what is UN 1017?" finds one row.
We rebuild rows from text positions instead of PyMuPDF's table finder, which
shifts wrapped substance names into the wrong row on some pages.

Glossary: a grey term in the left column, its definition on the right. Terms
are listed twice (by subject, then A to Z); each term becomes one section,
cited as [Glossary PoSA], keeping the subject it was listed under.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field

from rulerag.parse import PAGE_FURNITURE_RE, Section, Span, _is_running_header, colour_family

SAME_LINE = 2.5
UN_RE = re.compile(r"^(?P<marks>[^\w\s]*)\s*(?P<un>\d{4})$")
FOOTNOTE_RE = re.compile(r"^(?P<mark>[^\w\s\"'(\[•])\s+(?P<text>.+)")
TABLE_CAPTION_RE = re.compile(r"^Table \d+:")
DG_COLUMNS = ("UN", "Substance", "Dangerous", "Subsidiary", "Packing")
DG_TITLE = "Classes 2 to 9 list of UN numbers"
FOOTER_Y = 555.0  # page number and date along the bottom edge
NEW_TERM_GAP = 13.0  # lines of one term are ~10.7pt apart


@dataclass
class Line:
    text: str
    x0: float
    y0: float
    spans: list[Span]


def _content(page: list[list[Span]]) -> list[Span]:
    """Spans worth reading: no running header, footer or white tab text."""
    return [
        s
        for line in page
        for s in line
        if s.text.strip()
        and not _is_running_header(s)
        and colour_family(s.color) != "white"
        and not (s.y0 > FOOTER_Y and PAGE_FURNITURE_RE.fullmatch(s.text.strip()))
    ]


def visual_lines(spans: list[Span]) -> list[Line]:
    """Group spans into lines by height, reading left to right.

    Spans are joined as the PDF spaced them, so "Proceed" "-" "on" stays "Proceed-on".
    """
    lines: list[list[Span]] = []
    for s in sorted(spans, key=lambda s: (s.y1, s.x0)):
        if lines and abs(s.y1 - lines[-1][-1].y1) <= SAME_LINE:
            lines[-1].append(s)
        else:
            lines.append([s])
    out = []
    for group in lines:
        group.sort(key=lambda s: s.x0)
        text = group[0].text
        for prev, s in itertools.pairwise(group):
            gap = s.x0 - prev.x1
            if gap > 1.0 and not text.endswith(" ") and not s.text.startswith(" "):
                text += " "
            text += s.text
        text = " ".join(text.split())
        if text:
            out.append(Line(text, group[0].x0, min(s.y0 for s in group), group))
    out.sort(key=lambda ln: ln.y0)
    return out


# --- RS524 dangerous goods ------------------------------------------------


@dataclass
class _Row:
    un: str
    marks: str
    cells: list[list[tuple[int, Span]]]  # (page, span) per column
    page: int
    last_page: int = 0

    def column_text(self, col: int) -> str:
        """A cell's text; a cell that wraps onto the next page is read page by page."""
        pages = dict.fromkeys(p for p, _ in self.cells[col])
        text = ""
        for page in pages:
            for ln in visual_lines([s for p, s in self.cells[col] if p == page]):
                text = join_wrapped(text, ln.text) if text else ln.text
        return text


def _dg_columns(spans: list[Span]) -> tuple[list[float], float, float] | None:
    """Column x positions and the header's top and bottom, or None (no table here)."""
    heads = [s for s in spans if "Bold" in s.font]
    xs = []
    for name in DG_COLUMNS:
        match = [s for s in heads if s.text.strip() == name]
        if not match:
            return None
        xs.append(min(s.x0 for s in match))
    top = min(s.y0 for s in heads if s.text.strip() == "UN")
    bottom = max(s.y1 for s in heads if abs(s.y0 - top) < 30)
    return xs, top, bottom


def _column(x: float, xs: list[float]) -> int:
    col = 0
    for i, cx in enumerate(xs):
        if x >= cx - 2:
            col = i
    return col


def starts_un(ln: Line, xs: list[float]) -> re.Match | None:
    """The UN number at the start of a table row (spans in the first column)."""
    first = "".join(s.text for s in ln.spans if _column(s.x0, xs) == 0).strip()
    return UN_RE.match(first)


def _footnotes(lines: list[Line]) -> dict[str, str]:
    notes: dict[str, str] = {}
    mark = None
    for ln in lines:
        m = FOOTNOTE_RE.match(ln.text)
        if m:
            mark = m["mark"]
            notes[mark] = m["text"]
        elif mark:
            notes[mark] += " " + ln.text
    return notes


def parse_dangerous_goods(
    pages: list[list[list[Span]]],
    module: str = "RS524",
    source_file: str = "",
    issue: str | None = None,
    first_page: int = 1,
) -> list[Section]:
    intro: list[str] = []
    intro_page = first_page
    rows: list[_Row] = []
    note_lines: list[Line] = []
    for page_no, page in enumerate(pages, start=first_page):
        spans = [s for s in _content(page) if s.size < 12]
        found = _dg_columns(spans)
        if found is None:
            if rows:  # pages after the table: the rest of the footnotes
                note_lines += visual_lines(spans)
            continue
        xs, header_top, header_bottom = found
        if not rows:  # the note above the table on its first page
            above = visual_lines([s for s in spans if s.y1 < header_top])
            intro = [ln.text for ln in above if not TABLE_CAPTION_RE.match(ln.text)]
            intro_page = page_no

        body = [s for s in spans if s.y0 > header_bottom]
        starts = []  # (y0, match) for each line that starts a row
        for ln in visual_lines(body):
            m = starts_un(ln, xs)
            if m:
                starts.append((ln.y0, m))
            elif FOOTNOTE_RE.match(ln.text):  # footnotes below the last row
                note_lines += [x for x in visual_lines(body) if x.y0 >= ln.y0]
                body = [s for s in body if s.y0 < ln.y0 - 1]
                break

        page_rows = [_Row(m["un"], m["marks"], [[] for _ in xs], page_no) for _, m in starts]
        for s in body:
            col = _column(s.x0, xs)
            if col == 0:
                continue  # the UN number, already read
            i = sum(1 for y, _ in starts if y <= s.y0 + SAME_LINE) - 1
            row = page_rows[i] if i >= 0 else (rows[-1] if rows else None)
            if row is not None:  # i < 0: the previous page's last row wrapped onto this one
                row.cells[col].append((page_no, s))
                row.last_page = page_no
        rows += page_rows

    notes = _footnotes(note_lines)
    by_un: dict[str, list[_Row]] = {}
    for row in rows:
        by_un.setdefault(row.un, []).append(row)

    sections = []
    if intro or notes:
        text = " ".join(intro)
        if notes:
            text += "\nKey to symbols in the list:\n" + "\n".join(f"{m} {t}" for m, t in notes.items())
        sections.append(
            Section(module, "1", [DG_TITLE, "About this list"], text.strip(),
                    intro_page, intro_page, source_file, issue)
        )
    for un, group in by_un.items():
        names, lines = [], []
        for row in group:
            sub, cls, subsid, packing = (row.column_text(c) for c in range(1, 5))
            names.append(sub)
            lines.append(
                f"UN number: {un} | Substance: {sub} | Dangerous goods class: {cls or 'none shown'}"
                f" | Subsidiary hazard(s): {subsid or 'none shown'}"
                f" | Packing group: {packing or 'none shown'}"
            )
            lines += [f"Note ({m}): {notes[m]}" for m in row.marks if m in notes]
        name = " / ".join(dict.fromkeys(names))
        last = max(max(r.page, r.last_page) for r in group)
        sections.append(
            Section(module, f"UN{un}", [DG_TITLE, f"UN{un} {name}"], "\n".join(lines),
                    group[0].page, last, source_file, issue)
        )
    return sections


# --- Glossary ---------------------------------------------------------------


@dataclass
class _Term:
    words: list[str]
    subject: str | None
    page: int
    y0: float
    last_y: float
    definition: list[str] = field(default_factory=list)
    last_page: int = 0


def _is_term(s: Span) -> bool:
    return "Black" in s.font and colour_family(s.color) == "grey"


def join_wrapped(a: str, b: str) -> str:
    """Join two wrapped lines; "door-" + "locking" -> "door-locking"."""
    if a.endswith("-") and len(a) > 1 and a[-2].isalpha():
        return a + b
    return f"{a} {b}"


def _join_definition(lines: list[str]) -> str:
    """Join wrapped lines; each bullet starts a new line."""
    out: list[str] = []
    for text in lines:
        if text.startswith("•") or not out:
            out.append(text)
        else:
            out[-1] = join_wrapped(out[-1], text)
    return "\n".join(out)


def parse_glossary(
    pages: list[list[list[Span]]],
    module: str = "Glossary",
    source_file: str = "",
    issue: str | None = None,
    first_page: int = 1,
) -> list[Section]:
    terms: list[_Term | None] = []  # None: a heading ended the term before it
    subject: str | None = None
    for page_no, page in enumerate(pages, start=first_page):
        spans = _content(page)
        term_spans = [s for s in spans if _is_term(s) and s.size < 12]
        if not term_spans:
            continue  # cover, introduction, blank pages
        term_x = min(s.x0 for s in term_spans)
        def_x = min((s.x0 for s in spans if not _is_term(s) and s.x0 > term_x + 30), default=None)

        events = []  # (y, kind, text) in reading order
        for s in spans:
            if _is_term(s) and s.size >= 12:
                events.append((s.y0, "subject", s.text.strip()))
        for ln in visual_lines(term_spans):
            events.append((ln.y0, "term", ln.text))
        if def_x is not None:
            defs = [s for s in spans if not _is_term(s) and s.x0 >= def_x - 2 and s.size < 12]
            for ln in visual_lines(defs):
                events.append((ln.y0 + 2, "def", ln.text))  # after a term on the same line
        events.sort(key=lambda e: (e[0], e[1] != "subject"))

        for y, kind, text in events:
            if kind == "subject":
                # The A-Z half is headed by single letters, not subjects.
                subject = None if len(text) == 1 else text
                terms.append(None)
            elif kind == "term":
                last = terms[-1] if terms else None
                if last and last.page == page_no and y - last.last_y < NEW_TERM_GAP:
                    last.words.append(text)
                    last.last_y = y
                else:
                    terms.append(_Term([text], subject, page_no, y, y))
            else:
                current = next((t for t in reversed(terms) if t is not None), None)
                if current is not None:
                    current.definition.append(text)
                    current.last_page = page_no

    sections: dict[str, Section] = {}
    for t in terms:
        if t is None or not t.definition:
            continue
        term = t.words[0]
        for w in t.words[1:]:
            term = join_wrapped(term, w)
        key = term.lower()
        if key in sections:
            continue  # the A-Z listing repeats the subject listing
        definition = _join_definition(t.definition)
        path = [t.subject, term] if t.subject else [term]
        sections[key] = Section(
            module, term, path, f"{term}: {definition}",
            t.page, max(t.page, t.last_page), source_file, issue,
        )
    return list(sections.values())


SPECIAL_PARSERS = {"RS524": parse_dangerous_goods, "Glossary": parse_glossary}
