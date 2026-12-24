"""Spinner tests with fake streams (no real terminal needed)."""

import io
import time

from rulerag.spinner import Spinner


class FakeTTY(io.StringIO):
    def isatty(self):
        return True


def test_spinner_shows_dots_then_clears():
    out = FakeTTY()
    with Spinner("Thinking", stream=out, interval=0.01):
        time.sleep(0.08)
    text = out.getvalue()
    assert "\rThinking." in text and "Thinking.." in text
    assert text.endswith("\r")  # line cleared for the answer


def test_spinner_silent_when_not_a_terminal():
    out = io.StringIO()
    with Spinner("Thinking", stream=out, interval=0.01):
        time.sleep(0.03)
    assert out.getvalue() == ""


def test_stop_is_idempotent():
    out = FakeTTY()
    s = Spinner(stream=out, interval=0.01).start()
    s.stop()
    after = out.getvalue()
    s.stop()  # e.g. on_token stopped it, then the with-block exits
    assert out.getvalue() == after
