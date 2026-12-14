# SmartDocs Agent 2.0 – Evaluation Module

This directory contains a 24-question benchmark (`dataset.json`) and three sample company documents (`sample_docs/`) to evaluate SmartDocs Agent 2.0.

## Metrics Measured

1. **Retrieval Relevance Rate**: Fraction of supported questions where the expected source document is retrieved in the top-k FAISS chunks *and* at least 50% of expected key facts appear in those chunks.
2. **Answer Correctness Rate**: Fraction of supported questions where the generated answer contains at least 50% of the expected key facts (requires `GROQ_API_KEY`).
3. **Unsupported Safe Rate**: Fraction of out-of-scope questions where the system safely declines to answer or triggers the fallback response instead of hallucinating (requires `GROQ_API_KEY`).
4. **Average Response Time**: Mean wall-clock latency in seconds per question.

## How to Run

### Full End-to-End Evaluation (Requires `GROQ_API_KEY`)
```bash
python -m evaluation.evaluator --mode full
```

### Retrieval-Only Evaluation (Offline / No API Key Required)
```bash
python -m evaluation.evaluator --mode retrieval
```

Reports are saved to `evaluation/results/eval_report_<mode>.json`.
