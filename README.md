# RuleRAG

**A cited question-answering assistant for the GB Main Line Railway Rulebook, built with retrieval-augmented generation (RAG).**

Ask a question in plain English, like *"What do I do if I'm stopped at a signal and the SPT doesn't work?"*, and RuleRAG finds the relevant Rule Book clauses and answers **with citations** (e.g. `TW1 4.2`), so you can check the answer against the source.

Built by a train driver as a machine learning project. It covers retrieval, evaluation, and a comparison between RAG and fine-tuning.

> [!WARNING]
> **RuleRAG is a study aid, not an authoritative source.** It can be wrong. Always follow the official Rule Book, your company's instructions and the signaller. Never use this tool to make operational decisions.

## Status
🚧 Early development.

- [x] Repo setup
- [ ] PDF parsing into citable clauses
- [x] Retrieval: BM25, dense (bge-small) and hybrid (reciprocal rank fusion), plus recall@k/MRR evaluation
- [ ] Answer generation with citations (CLI)
- [ ] Evaluation set (written by a driver)
- [ ] Retrieval experiments: BM25 vs dense vs hybrid, with and without a reranker
- [ ] Fine-tuning comparison (LoRA)
- [ ] Gradio demo

## Rule Book content and copyright
The Rule Book is published by RSSB, which owns the copyright. **This repository contains no Rule Book text.** Download the modules yourself from RSSB's standards catalogue, put the PDFs in `data/raw/`, and run the pipeline locally. `data/` is git-ignored.

This project is independent and is not affiliated with or endorsed by RSSB.

## Quick start
```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.10+
pip install -e ".[dev]"
pytest

# Put the Rule Book PDFs in data/raw/, then:
rulerag-parse data/raw/ -o data/processed/sections.jsonl

# Search the clauses (hybrid by default; or -m bm25 / -m dense)
rulerag search "signal post telephone not working"
rulerag search                      # interactive

# Compare retrieval methods against the evaluation set
rulerag eval-retrieval eval/questions.jsonl
```

## Project layout
```
src/rulerag/      library code (parsing, retrieval, generation)
tests/            unit tests on synthetic data
eval/             evaluation set format and scripts
notebooks/        exploration and results
data/raw/         your Rule Book PDFs (git-ignored)
data/processed/   parsed sections (git-ignored)
```

## Versioning
The Rule Book is updated several times a year. Every parsed section records the module **issue** number. Results and answers should always state which issue they were built from.

## License
The code is released under the [MIT License](LICENSE). The license covers this code only, not the Rule Book, which remains RSSB copyright.
