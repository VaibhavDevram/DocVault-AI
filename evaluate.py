import argparse
import json
import re
from typing import Dict, Any, List

import pandas as pd
from rag_engine import DEFAULT_MODEL, LocalRAGAssistant, LocalRetriever, load_pdf_chunks


ABSTENTION_MARKERS = [
    "not found in the document",
    "not mentioned in the",
    "does not contain",
    "do not contain",
    "no information",
    "cannot be determined",
    "not specified in",
    "not provided in",
]


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-zA-Z0-9\s]", " ", s.lower())).strip()


def is_abstention(text: str) -> bool:
    t = text.lower()
    return any(m in t for m in ABSTENTION_MARKERS)


def score_answer(q_item: Dict[str, Any], pred: str) -> Dict[str, Any]:
    q_type = q_item["type"]
    abstained = is_abstention(pred)
    norm_pred = normalize(pred)

    if q_type == "unanswerable":
        correct = 1 if abstained else 0
        hallucinated = 0 if abstained else 1
    else:
        keywords = [normalize(k) for k in q_item.get("expected_keywords", []) if k.strip()]
        if not keywords:
            correct = 0 if abstained else 1
        else:
            hits = sum(1 for k in keywords if k in norm_pred)
            # Consider correct if >= 50% of expected keywords appear and model did not abstain
            correct = 1 if (not abstained and hits >= max(1, (len(keywords) + 1) // 2)) else 0
        hallucinated = 0

    return {
        "correct": correct,
        "abstained": 1 if abstained else 0,
        "hallucinated": hallucinated,
    }


def run_config(
    assistant: LocalRAGAssistant,
    questions: List[Dict[str, Any]],
    label: str,
) -> Dict[str, Any]:
    rows = []
    for item in questions:
        res = assistant.answer(item["question"])
        sc = score_answer(item, res["answer"])
        rows.append(
            {
                "id": item["id"],
                "type": item["type"],
                "question": item["question"],
                "expected": item.get("expected_answer", "Not found in the document."),
                f"{label}_answer": res["answer"],
                f"{label}_pages": str(res["pages"]),
                f"{label}_latency_s": res["latency_s"],
                f"{label}_memory_mb": res["memory_mb"],
                f"{label}_correct": sc["correct"],
                f"{label}_hallucinated": sc["hallucinated"],
            }
        )

    total = len(rows)
    easy = [r for r in rows if r["type"] == "easy"]
    hard = [r for r in rows if r["type"] == "hard"]
    unans = [r for r in rows if r["type"] == "unanswerable"]

    summary = {
        "config": label,
        "retriever": assistant.retriever_method,
        "chunk_size": assistant.chunk_size_words,
        "accuracy_pct": round(100 * sum(r[f"{label}_correct"] for r in rows) / total, 1),
        "easy_acc_pct": round(100 * sum(r[f"{label}_correct"] for r in easy) / max(1, len(easy)), 1),
        "hard_acc_pct": round(100 * sum(r[f"{label}_correct"] for r in hard) / max(1, len(hard)), 1),
        "unans_acc_pct": round(100 * sum(r[f"{label}_correct"] for r in unans) / max(1, len(unans)), 1),
        "hallucination_rate_pct": round(
            100 * sum(r[f"{label}_hallucinated"] for r in unans) / max(1, len(unans)), 1
        ),
        "avg_latency_s": round(sum(r[f"{label}_latency_s"] for r in rows) / total, 3),
        "peak_memory_mb": round(max(r[f"{label}_memory_mb"] for r in rows), 1),
    }
    return {"summary": summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description="Evaluate Local RAG Assistant (25 questions + ablation)")
    parser.add_argument("--pdf", required=True, help="Path to PDF document (40+ pages).")
    parser.add_argument("--questions", default="eval_questions.json", help="Path to 25-question JSON.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Local HF model (<4B params).")
    parser.add_argument("--chunk-size", type=int, default=220)
    parser.add_argument("--overlap", type=int, default=40)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    with open(args.questions, "r", encoding="utf-8") as f:
        questions = json.load(f)

    print(f"Loaded {len(questions)} evaluation questions from {args.questions}.")
    print("Initializing baseline (TF-IDF) assistant...")
    assistant = LocalRAGAssistant(
        pdf_path=args.pdf,
        model_name=args.model,
        retriever_method="tfidf",
        chunk_size_words=args.chunk_size,
        overlap_words=args.overlap,
        top_k=args.top_k,
    )
    print(f"Running BEFORE (TF-IDF) on {len(questions)} questions...")
    before = run_config(assistant, questions, label="before_tfidf")

    print("Switching ONLY retrieval method: tfidf -> bm25 (keeping model, chunk size, prompt identical)...")
    assistant.retriever_method = "bm25"
    assistant.retriever = LocalRetriever(assistant.chunks, method="bm25")
    print(f"Running AFTER (BM25) on {len(questions)} questions...")
    after = run_config(assistant, questions, label="after_bm25")

    # Merge rows into one CSV
    merged = []
    for rb, ra in zip(before["rows"], after["rows"]):
        row = dict(rb)
        for k, v in ra.items():
            if k not in row:
                row[k] = v
        merged.append(row)

    df = pd.DataFrame(merged)
    df.to_csv("evaluation_results.csv", index=False)

    sb, sa = before["summary"], after["summary"]

    # Pick 3 worst failures from the AFTER run
    failures = [r for r in after["rows"] if r["after_bm25_correct"] == 0]
    worst3 = failures[:3]

    md_lines = [
        "# Part B: Evaluation Results & Controlled Ablation",
        "",
        f"- **Model:** `{args.model}` (~{assistant.llm.param_count_billions():.2f}B parameters, local CPU)",
        f"- **Document:** `{args.pdf}` ({assistant.num_pages} pages, {len(assistant.chunks)} chunks)",
        f"- **Single Variable Changed:** Retrieval method (`tfidf` → `bm25`). Model, chunk size ({args.chunk_size} words), overlap ({args.overlap} words), top-k ({args.top_k}), and prompt were held constant.",
        "",
        "## Before vs. After Table",
        "",
        "| Metric | Before (TF-IDF) | After (BM25) | Change |",
        "|---|---:|---:|---:|",
        f"| Overall Accuracy (25 Qs) | {sb['accuracy_pct']}% | {sa['accuracy_pct']}% | {sa['accuracy_pct'] - sb['accuracy_pct']:+.1f}% |",
        f"| Easy Accuracy (10 Qs) | {sb['easy_acc_pct']}% | {sa['easy_acc_pct']}% | {sa['easy_acc_pct'] - sb['easy_acc_pct']:+.1f}% |",
        f"| Hard Accuracy (10 Qs) | {sb['hard_acc_pct']}% | {sa['hard_acc_pct']}% | {sa['hard_acc_pct'] - sb['hard_acc_pct']:+.1f}% |",
        f"| Unanswerable Abstention (5 Qs) | {sb['unans_acc_pct']}% | {sa['unans_acc_pct']}% | {sa['unans_acc_pct'] - sb['unans_acc_pct']:+.1f}% |",
        f"| Hallucination Rate (on Unanswerable) | {sb['hallucination_rate_pct']}% | {sa['hallucination_rate_pct']}% | {sa['hallucination_rate_pct'] - sb['hallucination_rate_pct']:+.1f}% |",
        f"| Avg Response Time (s/query) | {sb['avg_latency_s']}s | {sa['avg_latency_s']}s | {sa['avg_latency_s'] - sb['avg_latency_s']:+.3f}s |",
        f"| Peak Process RAM (MB) | {sb['peak_memory_mb']} MB | {sa['peak_memory_mb']} MB | {sa['peak_memory_mb'] - sb['peak_memory_mb']:+.1f} MB |",
        "",
        "## Three Worst Failures & What to Fix Next",
        "",
    ]

    if worst3:
        for i, f_row in enumerate(worst3, start=1):
            md_lines.extend([
                f"### Failure {i}: Q{f_row['id']} ({f_row['type']})",
                f"- **Question:** {f_row['question']}",
                f"- **Expected:** {f_row['expected']}",
                f"- **Model Answer:** {f_row['after_bm25_answer']}",
                f"- **Cited Pages:** {f_row['after_bm25_pages']}",
                "- **What to fix next:** Add hybrid retrieval (BM25 + dense local embeddings) and a stricter retrieval score threshold so low-relevance chunks trigger immediate abstention.",
                "",
            ])
    else:
        md_lines.append("All 25 benchmark questions passed in the BM25 run.")

    with open("evaluation_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print("\nSaved evaluation_results.csv and evaluation_summary.md")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
