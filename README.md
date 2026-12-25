# RuleRAG

**A cited question-answering assistant for the GB Main Line Railway Rulebook, built with retrieval-augmented generation (RAG).**

**RuleRAG is a study aid, not an authoritative source.** It can be wrong. Always follow the official Rule Book, your company's instructions and the signaller. Never use this tool to make operational decisions.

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

# Ask a question (needs Ollama running locally: https://ollama.com)
ollama pull qwen3:8b
rulerag ask "My train has failed and is being assisted in the rear. What must I do?"
rulerag ask "What's a PoSA?"        # definitions come from the Glossary
rulerag ask "What is UN 1017?"      # dangerous goods list (RS524)
rulerag ask                         # interactive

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
