import argparse
from rag_engine import DEFAULT_MODEL, LocalRAGAssistant


def print_result(result: dict) -> None:
    print("\n" + "=" * 72)
    print(f"Q: {result['question']}")
    print("-" * 72)
    print(f"A: {result['answer']}")
    print(f"\nSources (Pages: {result['pages']} | Latency: {result['latency_s']}s | RAM: {result['memory_mb']} MB):")
    for i, c in enumerate(result["citations"], start=1):
        print(f"  [{i}] Page {c['page']} (score={c['score']}): {c['snippet']}")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="On-Device AI Document QA Assistant (<4B Local LLM)")
    parser.add_argument("--pdf", required=True, help="Path to the public PDF document (40+ pages).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HuggingFace open-source model (<4B params).")
    parser.add_argument("--retriever", choices=["tfidf", "bm25"], default="bm25", help="Retrieval method.")
    parser.add_argument("--chunk-size", type=int, default=220, help="Chunk size in words.")
    parser.add_argument("--overlap", type=int, default=40, help="Chunk overlap in words.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of passages to retrieve.")
    parser.add_argument("--ask", type=str, default=None, help="Single question to ask.")
    parser.add_argument("--interactive", action="store_true", help="Run interactive Q&A loop.")
    args = parser.parse_args()

    print(f"Loading PDF: {args.pdf}")
    print(f"Loading local model: {args.model} (retriever={args.retriever}, chunk_size={args.chunk_size})")
    assistant = LocalRAGAssistant(
        pdf_path=args.pdf,
        model_name=args.model,
        retriever_method=args.retriever,
        chunk_size_words=args.chunk_size,
        overlap_words=args.overlap,
        top_k=args.top_k,
    )
    print(
        f"Ready! Pages={assistant.num_pages}, Chunks={len(assistant.chunks)}, "
        f"Params={assistant.llm.param_count_billions():.2f}B, RAM={assistant.get_memory_mb():.1f} MB"
    )

    if args.ask:
        print_result(assistant.answer(args.ask))
        return

    if args.interactive or not args.ask:
        print("\nType your question and press Enter (type 'exit' to quit).")
        while True:
            try:
                q = input("\nQuestion> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() in {"exit", "quit", "q"}:
                break
            print_result(assistant.answer(q))


if __name__ == "__main__":
    main()
