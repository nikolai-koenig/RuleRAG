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
