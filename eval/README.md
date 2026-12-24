# Evaluation set

`questions.jsonl` (not committed until reviewed) holds the hand-written test questions. Each line looks like this:

```json
{"id": "q001", "question": "...", "answer": "...", "citations": ["TW1 4.2"], "category": "degraded working", "difficulty": "medium"}
```

- **citations**: the clauses a correct answer must rely on (`MODULE CLAUSE`, matching the parser's `citation`).
- **answer**: write it in your own words, not copied from the Rule Book.
- **category / difficulty**: for breaking results down later.

See `questions.example.jsonl` for the format. It uses made-up content.

## Metrics (planned)
- **Retrieval:** recall@k and MRR against `citations`
- **Generation:** whether the answer sticks to the retrieved text, whether its citations are correct, and whether it says "I don't know" when it should
