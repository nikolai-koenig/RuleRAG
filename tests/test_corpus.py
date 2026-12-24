"""Chunking tests."""

from rulerag.corpus import chunk_section, chunk_sections
from rulerag.parse import Section


def make(text):
    return Section("XX1", "1.1", ["1 Head", "1.1 Sub"], text, 1, 2, responsible=["driver"])


def test_short_section_unchanged():
    s = make("Short text.")
    assert chunk_section(s, 50) == [s]


def test_long_section_split_at_paragraphs_keeps_citation():
    paras = [f"Paragraph {i} " + "word " * 20 for i in range(6)]
    chunks = chunk_section(make("\n".join(p.strip() for p in paras)), 50)
    assert len(chunks) == 3
    assert {c.citation for c in chunks} == {"XX1 1.1"}
    assert [(c.part, c.parts) for c in chunks] == [(1, 3), (2, 3), (3, 3)]
    assert chunks[1].label == "XX1 1.1 (2/3)"
    assert chunks[0].responsible == ["driver"] and chunks[0].heading_path == ["1 Head", "1.1 Sub"]
    # nothing lost, nothing duplicated
    assert sum(len(c.text.split()) for c in chunks) == sum(len(p.split()) for p in paras)


def test_bullet_chunk_gets_lead_in():
    text = "\n".join(["You must check the following:"] + [f"• item {i} " + "x " * 10 for i in range(6)])
    chunks = chunk_section(make(text), 40)
    assert len(chunks) > 1
    assert chunks[1].text.startswith("You must check the following: [continued]\n• item")


def test_very_long_paragraph_split_at_sentences():
    text = " ".join(f"Sentence number {i} has a few words in it." for i in range(30))
    chunks = chunk_section(make(text), 40)
    assert all(len(c.text.split()) <= 40 for c in chunks)
    assert all(c.text.endswith(".") for c in chunks)


def test_chunk_sections_flattens():
    secs = [make("short"), make("\n".join(["a " * 30] * 3))]
    assert len(chunk_sections(secs, 40)) == 1 + 3
