# One-Page Note: Tools Used, Time Spent & Week One Plan

## 1. Tools Used (and Where)
- **Open-Source Local LLM:** `Qwen/Qwen2.5-0.5B-Instruct` (~0.49B parameters, Apache 2.0) loaded locally via HuggingFace `transformers` + CPU PyTorch. No paid API and no cloud model used at inference time.
- **PDF & Retrieval Stack:** `pypdf` for page-aware PDF extraction, `scikit-learn` (`TfidfVectorizer` + cosine similarity) for the baseline retriever, `rank-bm25` (`BM25Okapi`) for the controlled ablation retriever.
- **Measurement & Data:** `psutil` for process RAM tracking, `time.perf_counter()` for per-query latency, `pandas` + `openpyxl` for the 25-question evaluation sheet and 25-university scoring sheet.
- **AI Assistance:** Used an AI coding assistant (Google Antigravity) to scaffold boilerplate code, structure the evaluation harness, and format the README/report templates. All architecture decisions, model selection, retrieval ablation design, and live execution results are verified locally and explainable line-by-line.

## 2. Time Spent Breakdown (~6.5 hours)
| Phase | Time |
|---|---|
| Environment setup, PDF selection & ingestion | 1.0 hr |
| Part A: Local RAG QA assistant with page citations | 1.5 hrs |
| Part B: 25-question benchmark, evaluation & TF-IDF vs BM25 ablation | 1.5 hrs |
| Part C: Public research & scoring of 25 Indian private universities | 1.0 hr |
| Part D: Pitch scripts, README, one-pager & dry-run verification | 1.5 hrs |

## 3. What I Would Build in Week One with Reducate.ai / Planto.ai
1. **Days 1–2 (Benchmark & Grounding):** Build a repeatable 50-question evaluation suite tailored to Coding Pro's real syllabus/handbook PDFs and Planto OS docs—tracking citation precision, abstention/hallucination rate, p95 latency, and peak RAM on a standard student laptop.
2. **Days 3–4 (Hybrid Retrieval + Citation UI):** Upgrade the retriever from pure lexical (`BM25`) to hybrid (`BM25` + small local embeddings like `bge-small-en-v1.5`) with a clean local web UI where clicking any citation highlights the exact PDF passage.
3. **Day 5 (Packaging for Pilots):** Quantize the local model (GGUF Q4 / ONNX) and package a one-command setup script so a university Dean or enterprise CTO can run a private, offline pilot on one department handbook in under 10 minutes—directly supporting the **Vani** / **Planto OS** privacy-first pitch.
