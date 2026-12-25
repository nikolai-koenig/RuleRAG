"""RuleRAG command line.

    rulerag ask "what do I do if the SPT fails"         # cited answer (Ollama)
    rulerag ask                                         # interactive
    rulerag search "what do I do if the SPT fails"      # just the clauses
    rulerag eval-retrieval eval/questions.jsonl         # compare methods
"""

from __future__ import annotations

import argparse
import os
import sys

# Keep model-loading noise out of the terminal.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import textwrap
from pathlib import Path

from rulerag.corpus import DEFAULT_CHUNK_WORDS, DEFAULT_SECTIONS, load_sections
from rulerag.generate import DEFAULT_HOST, DEFAULT_LLM
from rulerag.retrieve import DEFAULT_MODEL, METHODS, Hit, build_retriever
from rulerag.spinner import Spinner

DISCLAIMER = "Study aid only. Always check the official Rule Book."


def format_hit(hit: Hit, width: int = 100) -> str:
    s = hit.section
    pages = f"p.{s.page_start}" + (f"-{s.page_end}" if s.page_end != s.page_start else "")
    meta = ", ".join(x for x in [pages, f"Issue {s.issue}" if s.issue else ""] if x)
    path = " > ".join(s.heading_path)
    body = textwrap.shorten(s.text, 400, placeholder=" ...")
    return "\n".join(
        [
            f"[{hit.rank}] {s.label}  ({meta})  score={hit.score:.3f}",
            *([f"    {path}"] if path else []),
            textwrap.indent(textwrap.fill(body, width - 4), "    "),
        ]
    )


def _load_retriever(args: argparse.Namespace):
    with Spinner("Fetching"):
        return build_retriever(
            args.method, load_sections(args.sections), args.model, chunk_words=args.chunk_words
        )


def cmd_search(args: argparse.Namespace) -> int:
    retriever = _load_retriever(args)

    def run(query: str) -> None:
        print()
        with Spinner("Searching"):
            hits = retriever.search(query, args.k)
        for hit in hits:
            print(format_hit(hit), end="\n\n")

    _run_or_loop(args.query, run, f"RuleRAG search ({args.method})")
    return 0


def _run_or_loop(query_words: list[str], run, title: str) -> None:
    if query_words:
        run(" ".join(query_words))
        return
    print(f"{title}. {DISCLAIMER}  Empty line or Ctrl-D to quit.")
    while True:
        try:
            query = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not query:
            return
        run(query)


def cmd_ask(args: argparse.Namespace) -> int:
    from rulerag.generate import OllamaLLM, answer, group_by_clause

    retriever = _load_retriever(args)
    llm = OllamaLLM(args.llm, args.host)

    def run(question: str) -> None:
        print()
        spinner = Spinner("Thinking")

        def on_token(token: str) -> None:
            spinner.stop()  # the answer has started: clear "Thinking..."
            print(token, end="", flush=True)

        try:
            with spinner:
                a = answer(question, retriever, llm, args.k, on_token=on_token)
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            return
        print("\n\nSources:")
        groups = group_by_clause(a.hits)
        width = max((len(g[0].section.citation) for g in groups), default=0)
        cited = {c.lower() for c in a.citations}
        for group in groups:
            s = group[0].section
            mark = "*" if s.citation.lower() in cited else " "
            print(f"  {mark} {s.citation:<{width}}  {' > '.join(s.heading_path)}  (p.{s.page_start})")
        if a.unsupported:
            print(f"  ! Cited but not in the retrieved clauses: {', '.join(a.unsupported)}")
        print(f"  (* = cited in the answer)  {DISCLAIMER}")

    _run_or_loop(args.query, run, f"RuleRAG ({args.llm})")
    return 0


def cmd_eval_retrieval(args: argparse.Namespace) -> int:
    from rulerag.evaluate import evaluate_retriever, load_questions

    sections = load_sections(args.sections)
    questions = load_questions(args.questions)
    ks = (1, 3, 5, 10)
    cols = [f"recall@{k}" for k in ks] + ["mrr"]
    print(f"{'method':<8} " + " ".join(f"{c:>9}" for c in cols) + "      n")
    for method in args.methods:
        with Spinner(f"Evaluating {method}"):
            retriever = build_retriever(method, sections, args.model, chunk_words=args.chunk_words)
            r = evaluate_retriever(retriever, questions, ks)
        print(f"{method:<8} " + " ".join(f"{r[c]:>9.3f}" for c in cols) + f" {r['n']:>6}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rulerag", description=__doc__.splitlines()[0])
    ap.add_argument("--sections", type=Path, default=DEFAULT_SECTIONS)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="sentence-transformers model")
    ap.add_argument(
        "--chunk-words",
        type=int,
        default=DEFAULT_CHUNK_WORDS,
        help="split sections longer than this for retrieval (0 = whole sections)",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    a = sub.add_parser("ask", help="Answer a question with citations (local LLM via Ollama)")
    a.add_argument("query", nargs="*")
    a.add_argument("-k", type=int, default=6, help="chunks to retrieve for the LLM")
    a.add_argument("-m", "--method", choices=METHODS, default="hybrid")
    a.add_argument("--llm", default=DEFAULT_LLM, help="Ollama model name")
    a.add_argument("--host", default=DEFAULT_HOST)
    a.set_defaults(func=cmd_ask)

    s = sub.add_parser("search", help="Find the most relevant clauses")
    s.add_argument("query", nargs="*")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("-m", "--method", choices=METHODS, default="hybrid")
    s.set_defaults(func=cmd_search)

    e = sub.add_parser("eval-retrieval", help="Recall@k and MRR for each method")
    e.add_argument("questions", type=Path)
    e.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    e.set_defaults(func=cmd_eval_retrieval)

    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
