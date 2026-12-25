"""Tests for the dangerous goods list and glossary parsers, on made-up spans (no Rule Book text)."""

from rulerag.generate import check_citations, extract_citations
from rulerag.parse import Section, Span
from rulerag.reference import parse_dangerous_goods, parse_glossary, visual_lines
from rulerag.retrieve import Hit

BLACK, GREY, WHITE, LIGHT = 0x000000, 0x939598, 0xFFFFFF, 0xABABAB
COLS = [100, 130, 270, 330, 380]  # UN, substance, class, subsidiary, packing


def sp(text, x, y, font="Arial", size=9.0, color=BLACK):
    return Span(text, font, size, color, x, y, x + 4.5 * len(text), y + 9)


def furniture(n):
    return [
        [sp("Printing of this manual is not permitted", 140, 11, size=8, color=LIGHT)],
        [sp("Classes 2 to 9 list of UN numbers", 140, 5, "Arial-Black", 16, WHITE)],
        [sp(str(n), 380, 566, color=WHITE)],
    ]


def table_header():
    bold = "Arial-BoldMT"
    return [
        [sp("UN", COLS[0], 114, bold), sp("Substance", COLS[1], 114, bold),
         sp("Dangerous", COLS[2], 114, bold), sp("Subsidiary", COLS[3], 114, bold),
         sp("Packing", COLS[4], 114, bold)],
        [sp("Numb", COLS[0], 124, bold), sp("Goods", COLS[2], 124, bold),
         sp("Hazard(s)", COLS[3], 124, bold), sp("Group", COLS[4], 124, bold)],
        [sp("er", COLS[0], 134, bold), sp("Class", COLS[2], 134, bold)],
    ]


def row(y, un, name, cls, sub="", pg=""):
    cells = [sp(un, COLS[0], y), sp(name, COLS[1], y), sp(cls, COLS[2], y)]
    cells += [sp(sub, COLS[3], y)] if sub else []
    cells += [sp(pg, COLS[4], y)] if pg else []
    return cells


DG_PAGE_1 = [
    *furniture(3),
    [sp("This list is for reference only.", 57, 80)],
    [sp("Table 1: List of UN numbers", 57, 100)],
    *table_header(),
    row(150, "9001", "Fictionium, compressed", "2.2"),
    row(166, "†9002", "Imaginary acid", "8", "6.1", "II"),
    [sp("with more than 10% water", COLS[1], 176)],
    row(193, "9003", "Madeupine", "3", pg="I"),
    row(210, "9003", "Madeupine solution", "3", pg="III"),
    row(530, "9004", "Pretend powder, coated", "4.1", pg="III"),
]
DG_PAGE_2 = [
    *furniture(4),
    *table_header(),
    [sp("or granulated", COLS[1], 145)],  # the end of 9004's name, wrapped onto this page
    row(160, "9005", "Example gas", "2.3", "5.1, 8"),
    [sp("† Not a real substance.", 57, 500)],
]


def test_visual_lines_keep_pdf_spacing():
    spans = [sp("Proceed", 10, 50), Span("-", "X", 9, 0, 41.5, 49, 44.5, 58), sp("on", 44.5, 50)]
    assert visual_lines(spans)[0].text == "Proceed-on"


def test_dangerous_goods_rows():
    sections = parse_dangerous_goods([DG_PAGE_1, DG_PAGE_2], issue="1.2", first_page=3)
    by = {s.clause: s for s in sections}
    assert list(by) == ["1", "UN9001", "UN9002", "UN9003", "UN9004", "UN9005"]
    assert by["1"].text.startswith("This list is for reference only.")
    assert "Table 1" not in by["1"].text
    assert "† Not a real substance." in by["1"].text

    assert by["UN9001"].citation == "RS524 UN9001"
    assert by["UN9001"].heading_path[-1] == "UN9001 Fictionium, compressed"
    assert by["UN9001"].text == (
        "UN number: 9001 | Substance: Fictionium, compressed | Dangerous goods class: 2.2"
        " | Subsidiary hazard(s): none shown | Packing group: none shown"
    )
    assert "Substance: Imaginary acid with more than 10% water" in by["UN9002"].text
    assert "Subsidiary hazard(s): 6.1 | Packing group: II" in by["UN9002"].text
    assert "Note (†): Not a real substance." in by["UN9002"].text
    assert by["UN9003"].text.count("UN number: 9003") == 2  # one line per packing group
    assert "Pretend powder, coated or granulated" in by["UN9004"].text
    assert (by["UN9004"].page_start, by["UN9004"].page_end) == (3, 4)
    assert "Subsidiary hazard(s): 5.1, 8" in by["UN9005"].text


def term(text, y, x=100):
    return [sp(text, x, y, "Arial-Black", color=GREY)]


def define(text, y, x=185):
    return [sp(text, x, y)]


GLOSSARY_PAGE = [
    [sp("Printing of this manual is not permitted", 140, 11, size=8, color=LIGHT)],
    [sp("Terms by subject matter", 28, 20, "Arial-Black", 12, WHITE)],
    [sp("Imaginary Things", 100, 120, "Arial-Black", 14, GREY)],  # subject heading
    term("WOBS", 146), define("Wobbly object board system. A made-up", 147),
    define("board for testing.", 158),
    term("Flimsy", 173), term("door-", 184), term("locking", 195),
    define("A lock that:", 174),
    [sp("•", 185, 190, "Cambria", color=0x6D6E71), sp("is pretend, or", 199, 189)],
    [sp("•", 185, 205, "Cambria", color=0x6D6E71), sp("is only an", 199, 204)],
    define("example.", 215, x=199),
    [sp("2", 33, 573, "Arial-BoldMT"), sp("09/23", 345, 573, "Arial-BoldMT")],
]
ALPHABETICAL_PAGE = [
    [sp("A", 60, 123, "Arial-Black", 14, GREY)],
    term("WOBS", 146, x=60), define("Wobbly object board system. A made-up", 147, x=143),
    define("board for testing.", 158, x=143),
    term("Zed", 173, x=60), define("The last term.", 174, x=143),
]


def test_glossary_terms():
    sections = parse_glossary([GLOSSARY_PAGE, ALPHABETICAL_PAGE], issue="7", first_page=2)
    by = {s.clause: s for s in sections}
    assert list(by) == ["WOBS", "Flimsy door-locking", "Zed"]  # WOBS only once
    assert by["WOBS"].citation == "Glossary WOBS"
    assert by["WOBS"].heading_path == ["Imaginary Things", "WOBS"]
    assert by["WOBS"].text == "WOBS: Wobbly object board system. A made-up board for testing."
    assert by["Flimsy door-locking"].text == (
        "Flimsy door-locking: A lock that:\n• is pretend, or\n• is only an example."
    )
    assert by["Zed"].heading_path == ["Zed"]  # the A-Z half has no subjects
    assert by["Zed"].page_start == 3


def _hit(module, clause):
    return Hit(Section(module, clause, [], "text", 1, 1), 1.0, 1)


def test_reference_citations():
    text = "It is a board [Glossary WOBS]. Class 8 [RS524 UN 9002; Glossary Zed] [XX1 1.2]."
    assert extract_citations(text) == ["Glossary WOBS", "RS524 UN9002", "Glossary Zed", "XX1 1.2"]
    hits = [_hit("Glossary", "WOBS"), _hit("RS524", "UN9002"), _hit("XX1", "1.2")]
    _cited, unsupported = check_citations("[glossary wobs] [RS524 UN9002] [Glossary Zed]", hits)
    assert unsupported == ["Glossary Zed"]


class FixedRetriever:
    name = "fixed"

    def __init__(self, sections):
        self.sections = sections

    def search(self, query, k=5):
        return [Hit(s, 1.0 / r, r) for r, s in enumerate(self.sections[:k], start=1)]


def test_glossary_lookup_puts_definition_first():
    from rulerag.retrieve import GlossaryLookup

    clauses = [Section("XX1", f"1.{i}", [], "uses WOBS a lot", 1, 1) for i in range(1, 4)]
    wobs = Section("Glossary", "Wobbly Object Board (WOBS)", [], "definition", 9, 9)
    pilot = Section("Glossary", "Pilot", [], "definition", 9, 9)
    retriever = GlossaryLookup(FixedRetriever([*clauses, wobs, pilot]), [*clauses, wobs, pilot])

    def top(query, k=3):
        return [h.section.citation for h in retriever.search(query, k)]

    assert top("What's a WOBS?")[0] == "Glossary Wobbly Object Board (WOBS)"
    assert top("what does wobbly object board mean")[0] == "Glossary Wobbly Object Board (WOBS)"
    assert top("wobs")[0] == "Glossary Wobbly Object Board (WOBS)"  # just the term
    assert top("What are pilots?")[0] == "Glossary Pilot"
    assert len(top("What's a WOBS?")) == 4  # added on top of the k results
    assert top("What do I do when the WOBS fails?") == ["XX1 1.1", "XX1 1.2", "XX1 1.3"]
    assert [h.rank for h in retriever.search("what is a pilot", 3)] == [1, 2, 3, 4]
