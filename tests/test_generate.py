"""Generation tests with a fake LLM (no Ollama needed)."""

from rulerag.generate import (
    NOT_FOUND,
    answer,
    build_messages,
    check_citations,
    extract_citations,
)
from rulerag.parse import Section
from rulerag.retrieve import Hit


def hit(module, clause, text, rank=1):
    s = Section(module, clause, [f"{clause} Heading"], text, 1, 1, responsible=["driver"])
    return Hit(s, 1.0, rank)


HITS = [hit("XX1", "1.1", "You must stop."), hit("XX2", "2.3", "Tell the signaller.", 2)]


class FakeLLM:
    """Streams the reply word by word, like a real model's tokens."""

    name = "fake"

    def __init__(self, reply):
        self.reply = reply

    def stream(self, messages):
        for i, w in enumerate(self.reply.split(" ")):
            yield w if i == 0 else " " + w


class FakeRetriever:
    def search(self, query, k=5):
        return HITS[:k]


def test_prompt_contains_clauses_and_citations():
    msgs = build_messages("What now?", HITS)
    user = msgs[1]["content"]
    assert msgs[0]["role"] == "system" and NOT_FOUND in msgs[0]["content"]
    assert "[XX1 1.1]" in user and "[XX2 2.3]" in user
    assert "Responsible: driver" in user and "Question: What now?" in user


def test_extract_citations():
    text = "Stop [XX1 1.1]. Then call [XX2 2.3; XX1 1.1] and see [TW1 4.2.1]. Not 1.2."
    assert extract_citations(text) == ["XX1 1.1", "XX2 2.3", "TW1 4.2.1"]


def test_unsupported_citations_flagged():
    cited, unsupported = check_citations("Do it [XX1 1.1] and [ZZ9 9.9].", HITS)
    assert cited == ["XX1 1.1", "ZZ9 9.9"]
    assert unsupported == ["ZZ9 9.9"]


def test_answer_end_to_end():
    llm = FakeLLM("You must stop [XX1 1.1] and tell the signaller [XX2 2.3].")
    streamed = []
    a = answer("What now?", FakeRetriever(), llm, k=2, on_token=streamed.append)
    assert a.text == "You must stop [XX1 1.1] and tell the signaller [XX2 2.3]."
    assert "".join(streamed) == a.text
    assert a.citations == ["XX1 1.1", "XX2 2.3"] and a.unsupported == []
    assert not a.declined


def test_declined_answer():
    a = answer("Unknown?", FakeRetriever(), FakeLLM(NOT_FOUND), k=2)
    assert a.declined and a.citations == []
