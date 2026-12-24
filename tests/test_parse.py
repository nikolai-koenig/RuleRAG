"""Parser tests on synthetic spans that mimic the Rule Book layout (no Rule Book text)."""

from pathlib import Path

from rulerag.parse import (
    BLUE,
    CYAN,
    GREEN,
    WHITE,
    Span,
    classify,
    detect_issue,
    detect_module,
    parse_spans,
)

BLACK = 0x000000


def sp(text, y, font="ArialMT", size=9.0, color=BLACK, x=90.0):
    return [Span(text, font, size, color, x, y, x + 5 * len(text))]


def header():
    return [sp("Uncontrolled when printed", 8, "Arial", 6.0, 0x7F807F), sp("section", 14, size=10, color=WHITE)]


def footer(n):
    return [sp(str(n), 566, "Arial-BoldMT", color=CYAN), sp("09/26", 566, "Arial-BoldMT", color=CYAN)]


COVER = [sp("Rule Book Module XX1", 100, "BrutalType", 13, 0x1E2052), sp("Issue 99", 120, "BrutalType", 13, 0x1E2052)]
CONTENTS = [sp("Contents", 28, size=12, color=WHITE), sp("1 Should not appear", 100, "Arial-Black", 11.5)]

PAGE_A = [
    *header(),
    sp("1", 78, size=52, color=CYAN, x=53),
    sp("Example section", 110, "Arial-Black", 14),
    sp("1.1", 180, "Arial-Black", 11.5, CYAN),
    sp("First topic", 180, "Arial-Black", 11.5, x=115),
    sp("You must do the first thing", 206),
    sp("and carry on doing it.", 217),
    sp("driver", 206, "Arial-BoldMT", color=GREEN, x=14),
    sp("assisting", 216, "Arial-BoldMT", color=GREEN, x=14),
    sp("A new paragraph after a gap:", 240),
    sp("•", 255, color=CYAN),
    sp("first bullet", 255, x=100),
    sp("•", 266, color=CYAN),
    sp("second bullet.", 266, x=100),
    *footer(1),
]
PAGE_B = [
    *header(),
    sp("1.2", 100, "Arial-Black", 11.5, CYAN, x=28),
    sp("Second topic", 100, "Arial-Black", 11.5, x=55),
    sp("The people responsible:", 120, "Arial-ItalicMT", 10, GREEN, x=28),
    sp("driver, signaller", 121, "Arial-BoldItalicMT", color=GREEN, x=140),
    sp("Use GSM", 140, x=28) + [Span("-", "ArialUnicodeMS", 9, BLACK, 63, 139, 66)]
    + [Span("R radio.", "ArialMT", 9, BLACK, 66, 140, 100)],
    [Span("See module TW5 ", "ArialMT", 9, BLACK, 28, 150, 80),
     Span("Italic title", "Arial-ItalicMT", 9, BLACK, 80, 150, 130)],
    sp("Diagram XX.1", 165, color=BLUE, x=28),
    *footer(2),
]


def parse():
    return parse_spans([COVER, CONTENTS, PAGE_A, PAGE_B], module="XX1", issue="99")


def test_classify_page_furniture():
    assert classify(header()[0][0]) == "skip"
    assert classify(footer(3)[0][0]) == "skip"
    assert classify(PAGE_A[2][0]) == "section_no"


def test_sections_and_headings():
    secs = parse()
    assert [s.citation for s in secs] == ["XX1 1.1", "XX1 1.2"]
    assert secs[0].heading_path == ["1 Example section", "1.1 First topic"]
    assert (secs[1].page_start, secs[1].page_end) == (4, 4)


def test_paragraphs_and_bullets():
    text = parse()[0].text
    assert text.split("\n") == [
        "You must do the first thing and carry on doing it.",
        "A new paragraph after a gap:",
        "• first bullet",
        "• second bullet.",
    ]
    assert "Should not appear" not in text and "09/26" not in text


def test_responsible_and_inline_joins():
    a, b = parse()
    assert a.responsible == ["driver assisting"]
    assert b.responsible == ["driver", "signaller"]
    assert b.text.split("\n") == ["Use GSM-R radio. See module TW5 Italic title", "[Diagram XX.1]"]


def test_detect_module_and_issue():
    assert detect_module(Path("GERT8000-TW1-Iss-23.pdf")) == "TW1"
    assert detect_module(Path("x.pdf"), "Rule Book Module SP GERT8000-SP Issue 8") == "SP"
    assert detect_issue(Path("GERT8000-TW1-Iss-23.pdf")) == "23"
    assert detect_issue(Path("x.pdf"), "GERT8000-G1 Issue 11 | December 2026") == "11"


def test_colour_family_groups_shades():
    from rulerag.parse import colour_family

    assert colour_family(0x10BBBE) == colour_family(0x008997) == colour_family(0x404FA1) == "accent"
    assert colour_family(0x0BB14B) == colour_family(0x0CB14B) == "green"
    assert colour_family(0x000000) == colour_family(0x231F20) == "black"
    assert colour_family(0x808285) == "grey" and colour_family(0xFFFFFF) == "white"


def test_find_parts_from_bookmarks():
    from rulerag.parse import Part, find_parts

    toc = [
        [1, "Train driver manual front cover", 1],
        [1, "AC issue 10", 5],
        [2, "1 Definitions", 13],
        [1, "T3 ERTMS issue 4.1", 77],
        [1, "Back cover", 120],
    ]
    assert find_parts(toc, 120) == [Part("AC", "10", 5, 76), Part("T3-ERTMS", "4.1", 77, 119)]
    assert find_parts([[1, "AC issue 10", 1]], 50) == []  # single module: not a manual


def test_repeated_section_banner_does_not_split():
    banner = [
        sp("1", 0, "Arial-Black", 40, WHITE, x=94),
        sp("Banner title", 5, "Arial-Black", 16, WHITE, x=142),
    ]
    p1 = [*banner, sp("1.1", 110, "Arial-Black", 11.5), sp("Topic", 110, "Arial-Black", 11.5, x=124),
          sp("Text on page one that continues", 150)]
    p2 = [*banner, sp("onto page two.", 150)]
    (sec,) = parse_spans([p1, p2], module="RS1")
    assert sec.clause == "1.1" and sec.heading_path == ["1 Banner title", "1.1 Topic"]
    assert sec.text == "Text on page one that continues onto page two."
    assert (sec.page_start, sec.page_end) == (1, 2)


def test_format_table_rows_and_wrapped_cells():
    from rulerag.parse import format_table

    rows = [
        ["Code", "Meaning"],
        ["1", "Stop"],
        ["2-2", "Do not open doors (driver and guard to speak to\none another)"],
        ["Repeat back", "Repeat all of the message back"],
        ["", "to me"],
        ["Express passenger train\nNominated postal train", "1"],
    ]
    assert format_table(rows) == [
        "Code: 1 | Meaning: Stop",
        "Code: 2-2 | Meaning: Do not open doors (driver and guard to speak to one another)",
        "Code: Repeat back | Meaning: Repeat all of the message back to me",
        "Code: Express passenger train; Nominated postal train | Meaning: 1",
    ]
    assert format_table([["Just a box"]]) == []


def test_table_span_becomes_rows():
    from rulerag.parse import TABLE_FONT

    page = [
        sp("1", 78, size=52, color=CYAN, x=53),
        sp("Codes", 110, "Arial-Black", 14),
        sp("Use these codes:", 150),
        [Span("Code: 1 | Meaning: Stop\nCode: 2 | Meaning: Go", TABLE_FONT, 9, 0, 90, 170, 300, 220)],
        sp("After the table.", 240),
    ]
    (sec,) = parse_spans([page], module="XX1")
    assert sec.text.split("\n") == [
        "Use these codes:",
        "Code: 1 | Meaning: Stop",
        "Code: 2 | Meaning: Go",
        "After the table.",
    ]
