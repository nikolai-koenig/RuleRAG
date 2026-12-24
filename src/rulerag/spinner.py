"""A small "Thinking........." indicator for the terminal while we wait."""

from __future__ import annotations

import sys
import threading
from typing import TextIO


class Spinner:
    """Shows `message` with dots counting up, until stop() (or the end of a `with` block).

    Writes to stderr and only animates in a real terminal, so piped or
    redirected output stays clean. stop() is safe to call more than once.
    """

    def __init__(
        self,
        message: str = "Thinking",
        stream: TextIO | None = None,
        interval: float = 0.3,
        max_dots: int = 9,
    ):
        self.message = message
        self.stream = stream if stream is not None else sys.stderr
        self.interval = interval
        self.max_dots = max_dots
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _frame(self, dots: int) -> str:
        return f"\r{self.message}{'.' * dots}{' ' * (self.max_dots - dots)}"

    def _run(self) -> None:
        dots = 1
        while True:
            self.stream.write(self._frame(dots))
            self.stream.flush()
            if self._stop.wait(self.interval):
                break
            dots = dots % self.max_dots + 1

    def start(self) -> Spinner:
        isatty = getattr(self.stream, "isatty", lambda: False)
        if self._thread is None and isatty():
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        if self._thread is None or self._stop.is_set():
            return
        self._stop.set()
        self._thread.join()
        # Clear the line so the answer starts where the spinner was.
        self.stream.write("\r" + " " * (len(self.message) + self.max_dots) + "\r")
        self.stream.flush()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
