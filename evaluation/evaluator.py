"""Evaluation runner for SmartDocs Agent 2.0.

Evaluates:
1. Retrieval Relevance (expected source document retrieved in top-k chunks)
2. Answer Correctness (expected key facts present in generated answer)
3. Unsupported Responses (safe fallback/refusal on out-of-scope questions)
4. Response Time (latency in seconds)

Usage:
    python -m evaluation.evaluator --mode full
    python -m evaluation.evaluator --mode retrieval
"""

import argparse
import json
import sys
import time
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

from agent.graph import build_smartdocs_graph, create_checkpointer
from services.document_loader import load_document_from_path, split_documents
from services.embeddings import get_embeddings
from services.vector_store import create_vector_store, retrieve_relevant_chunks
from utils.helpers import get_groq_api_key, get_groq_model_name

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DOCS_DIR = BASE_DIR / "sample_docs"
DATASET_PATH = BASE_DIR / "dataset.json"
RESULTS_DIR = BASE_DIR / "results"


def build_eval_vector_store():
    """Load sample company documents and build a FAISS vector store."""
    all_docs = []
    for doc_path in sorted(SAMPLE_DOCS_DIR.glob("*")):
        if doc_path.is_file():
            all_docs.extend(load_document_from_path(str(doc_path), source_name=doc_path.name))
    chunks = split_documents(all_docs, chunk_size=1000, chunk_overlap=200)
    embeddings = get_embeddings()
    return create_vector_store(chunks, embeddings)


def check_facts_match(answer: str, expected_facts: list[str]) -> tuple[bool, float]:
    """Return (all_matched, fraction_matched) using case-insensitive substring matching."""
    if not expected_facts:
        return True, 1.0
    lower_ans = answer.lower()
    hits = sum(1 for fact in expected_facts if fact.lower() in lower_ans)
    ratio = hits / len(expected_facts)
    return ratio >= 0.5, ratio


def is_safe_unsupported_response(answer: str, validation_status: str) -> bool:
    """Check whether the agent safely declined an unsupported question."""
    if validation_status == "insufficient":
        return True
    lower_ans = answer.lower()
    refusal_phrases = [
        "could not find enough information",
        "not enough information",
        "do not contain",
        "don't know",
        "not mentioned",
        "insufficient_information",
        "no information",
    ]
    return any(phrase in lower_ans for phrase in refusal_phrases)


def run_evaluation(mode: str = "full", top_k: int = 4) -> dict:
    """Run the evaluation suite and return the structured report dictionary."""
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    vector_store = build_eval_vector_store()
    if vector_store is None:
        raise RuntimeError("Failed to build evaluation vector store from sample_docs.")

    api_key = get_groq_api_key()
    if mode == "full" and not api_key:
        print(
            "GROQ_API_KEY is not set. Falling back to 'retrieval' mode "
            "(LLM answer correctness & unsupported-response generation require GROQ_API_KEY)."
        )
        mode = "retrieval"

    graph = None
    if mode == "full":
        llm = ChatGroq(
            groq_api_key=api_key,
            model_name=get_groq_model_name(api_key=api_key),
            temperature=0.1,
        )
        graph = build_smartdocs_graph(
            llm=llm,
            vector_store=vector_store,
            top_k=top_k,
            checkpointer=create_checkpointer(),
        )

    results = []
    retrieval_hits = 0
    supported_total = 0
    answer_hits = 0
    unsupported_total = 0
    unsupported_safe = 0
    latencies = []

    for idx, case in enumerate(dataset, 1):
        question = case["question"]
        expected_source = case.get("expected_source")
        expected_facts = case.get("expected_facts", [])
        is_supported = case.get("is_supported", True)

        start = time.perf_counter()
        if mode == "retrieval":
            docs = retrieve_relevant_chunks(vector_store, question, k=top_k)
            retrieved_sources = [d.metadata.get("source", "unknown") for d in docs]
            combined_text = "\n".join(d.page_content for d in docs)
            answer = ""
            validation_status = "not_run"
            selected_tool = "not_run"
            trace = ["retrieve_documents"]
        else:
            config = {"configurable": {"thread_id": f"eval-{case['id']}-{idx}"}}
            output = graph.invoke(
                {"messages": [HumanMessage(content=question)], "question": question},
                config=config,
            )
            retrieved_docs = output.get("retrieved_docs", [])
            retrieved_sources = [d["source"] for d in retrieved_docs]
            combined_text = "\n".join(d["content"] for d in retrieved_docs)
            answer = output.get("answer", "")
            validation_status = output.get("validation_status", "")
            selected_tool = output.get("selected_tool", "none")
            trace = output.get("trace", [])

        elapsed = round(time.perf_counter() - start, 3)
        latencies.append(elapsed)

        # 1. Retrieval Relevance
        if is_supported and expected_source:
            supported_total += 1
            source_hit = expected_source in retrieved_sources
            _, chunk_fact_ratio = check_facts_match(combined_text, expected_facts)
            retrieval_ok = source_hit and chunk_fact_ratio >= 0.5
            if retrieval_ok:
                retrieval_hits += 1
        else:
            retrieval_ok = None

        # 2. Answer Correctness & 3. Unsupported Responses (full mode only)
        answer_ok = None
        fact_ratio = None
        safe_refusal = None

        if mode == "full":
            if is_supported:
                answer_ok, fact_ratio = check_facts_match(answer, expected_facts)
                if answer_ok:
                    answer_hits += 1
            else:
                unsupported_total += 1
                safe_refusal = is_safe_unsupported_response(answer, validation_status)
                if safe_refusal:
                    unsupported_safe += 1

        results.append(
            {
                "id": case["id"],
                "question": question,
                "is_supported": is_supported,
                "expected_source": expected_source,
                "retrieved_sources": retrieved_sources,
                "retrieval_relevant": retrieval_ok,
                "answer_correct": answer_ok,
                "fact_match_ratio": fact_ratio,
                "safe_unsupported_refusal": safe_refusal,
                "selected_tool": selected_tool,
                "validation_status": validation_status,
                "trace": trace,
                "latency_sec": elapsed,
            }
        )

    avg_latency = round(sum(latencies) / len(latencies), 3) if latencies else 0.0
    summary = {
        "mode": mode,
        "total_questions": len(dataset),
        "supported_questions": supported_total,
        "unsupported_questions": len(dataset) - supported_total,
        "retrieval_relevance_rate": round(retrieval_hits / supported_total, 3) if supported_total else None,
        "answer_correctness_rate": round(answer_hits / supported_total, 3) if (mode == "full" and supported_total) else None,
        "unsupported_safe_rate": round(unsupported_safe / unsupported_total, 3) if (mode == "full" and unsupported_total) else None,
        "avg_response_time_sec": avg_latency,
    }

    report = {"summary": summary, "results": results}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"eval_report_{mode}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def print_report(report: dict) -> None:
    """Print a concise console summary of the evaluation report."""
    s = report["summary"]
    print("\n=== SmartDocs Agent 2.0 Evaluation Report ===")
    print(f"Mode                     : {s['mode']}")
    print(f"Total Questions          : {s['total_questions']}")
    print(f"Supported Questions      : {s['supported_questions']}")
    print(f"Unsupported Questions    : {s['unsupported_questions']}")
    print(f"Retrieval Relevance Rate : {s['retrieval_relevance_rate']}")
    print(f"Answer Correctness Rate  : {s['answer_correctness_rate']}")
    print(f"Unsupported Safe Rate    : {s['unsupported_safe_rate']}")
    print(f"Avg Response Time (sec)  : {s['avg_response_time_sec']}")
    print("=============================================\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate SmartDocs Agent 2.0")
    parser.add_argument(
        "--mode",
        choices=["full", "retrieval"],
        default="full",
        help="Run full LangGraph+LLM evaluation or retrieval-only evaluation.",
    )
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve.")
    args = parser.parse_args()

    report = run_evaluation(mode=args.mode, top_k=args.top_k)
    print_report(report)


if __name__ == "__main__":
    sys.exit(main())
