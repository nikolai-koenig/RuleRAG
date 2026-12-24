"""RuleRAG command line.

    rulerag search "what do I do if the SPT fails"      # one query
    rulerag search                                      # interactive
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

from rulerag.corpus import DEFAULT_SECTIONS, load_sections
from rulerag.retrieve import DEFAULT_MODEL, METHODS, Hit, build_retriever

DISCLAIMER = "Study aid only. Always check the official Rule Book."


def format_hit(hit: Hit, width: int = 100) -> str:
    s = hit.section
    pages = f"p.{s.page_start}" + (f"-{s.page_end}" if s.page_end != s.page_start else "")
    meta = ", ".join(x for x in [pages, f"Issue {s.issue}" if s.issue else ""] if x)
    path = " > ".join(s.heading_path)
    body = textwrap.shorten(s.text, 400, placeholder=" ...")
    return "\n".join(
        [
            f"[{hit.rank}] {s.citation}  ({meta})  score={hit.score:.3f}",
            *([f"    {path}"] if path else []),
            textwrap.indent(textwrap.fill(body, width - 4), "    "),
        ]
    )


def cmd_search(args: argparse.Namespace) -> int:
    retriever = build_retriever(args.method, load_sections(args.sections), args.model)

    def run(query: str) -> None:
        print()
        for hit in retriever.search(query, args.k):
            print(format_hit(hit), end="\n\n")

    if args.query:
        run(" ".join(args.query))
    else:
        print(f"RuleRAG search ({args.method}). {DISCLAIMER}  Empty line or Ctrl-D to quit.")
        while True:
            try:
                query = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not query:
                break
            run(query)
    return 0


def cmd_eval_retrieval(args: argparse.Namespace) -> int:
    from rulerag.evaluate import evaluate_retriever, load_questions

    sections = load_sections(args.sections)
    questions = load_questions(args.questions)
    ks = (1, 3, 5, 10)
    cols = [f"recall@{k}" for k in ks] + ["mrr"]
    print(f"{'method':<8} " + " ".join(f"{c:>9}" for c in cols) + "      n")
    for method in args.methods:
        r = evaluate_retriever(build_retriever(method, sections, args.model), questions, ks)
        print(f"{method:<8} " + " ".join(f"{r[c]:>9.3f}" for c in cols) + f" {r['n']:>6}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rulerag", description=__doc__.splitlines()[0])
    ap.add_argument("--sections", type=Path, default=DEFAULT_SECTIONS)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="sentence-transformers model")
    sub = ap.add_subparsers(dest="command", required=True)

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
