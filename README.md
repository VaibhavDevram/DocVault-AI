# On-Device AI Document QA Assistant (<4B Local LLM)

A **100% local, privacy-first AI assistant** built for **Assignment 1: AI and Data Science Intern** (Reducate.ai | Planto.ai).
It answers questions over a **100-page public PDF** entirely on your own laptop—**no paid APIs, no cloud models, no internet required after setup**—and always shows the exact **page numbers and passages** it used.

---

## Live Demo Screenshot

![Live offline demo of the On-Device AI Assistant](assets/demo_output.png)

---

## How It Works (Simple Explanation)

Think of this assistant like a smart librarian who **never leaves the room** and **never guesses**:

1. **Read & Split the PDF (`rag_engine.py`):**
   We extract text page-by-page from a 100-page public PDF (*GPT-4 Technical Report*) and split it into 283 overlapping chunks of 220 words each, keeping the exact page number attached to every chunk.
2. **Find the Best Passages (Retrieval):**
   When you ask a question, the retriever finds the top 3 most relevant chunks using either **TF-IDF** (baseline) or **BM25** (ablated upgrade).
3. **Answer Locally with Citations (`Qwen/Qwen2.5-0.5B-Instruct`):**
   A small open-source model (**0.49B parameters**, well under the 4B limit) reads only those 3 passages and writes a concise answer—or replies `"Not found in the document."` if the answer isn't there.

---

## Honest Results & Controlled Ablation (Part B)

We wrote **25 test questions**: 10 easy, 10 hard, and 5 unanswerable traps (not in the PDF).
We ran the exact same test twice, changing **only one thing**: the retrieval method (`TF-IDF` → `BM25`).

![Before vs After TF-IDF vs BM25 Ablation Chart](assets/ablation_chart.png)

| Metric | Before (TF-IDF) | After (BM25) | Change |
|---|---:|---:|---:|
| **Overall Accuracy (25 Qs)** | **60.0%** | **68.0%** | **+8.0%** |
| Easy Accuracy (10 Qs) | 30.0% | 60.0% | +30.0% |
| Hard Accuracy (10 Qs) | 70.0% | 60.0% | -10.0% |
| Unanswerable Abstention (5 Qs) | 100.0% | 100.0% | +0.0% |
| Hallucination Rate (Unanswerable) | 0.0% | 0.0% | +0.0% |
| Avg Response Time (s/query) | 6.185s | 5.945s | -0.240s |
| Peak Process RAM (MB) | 2530.3 MB | 2518.1 MB | -12.2 MB |

### Key Takeaway (3 Worst Failures)
All three worst failures (**Q6**, **Q7**, **Q8**) were **false abstentions** (`"Not found in the document."`) even though BM25 retrieved the right pages (`[1, 6]`, `[1, 2]`, `[2, 4]`). Keeping the prompt strict held hallucinations at **0.0%** on a 0.49B model, at the cost of being overly cautious on some easy facts. See [`evaluation_summary.md`](evaluation_summary.md) and [`evaluation_results.csv`](evaluation_results.csv) for full details.

---

## Run It Yourself in Under 10 Minutes

### 1. Clone & install dependencies
```bash
pip install -r requirements.txt
# Optional: smaller CPU-only PyTorch wheel
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 2. Ask a question (Part A)
```bash
python app.py --pdf data/document.pdf --retriever bm25 --ask "What post-training method was used to align GPT-4?"
```
Or launch interactive mode:
```bash
python app.py --pdf data/document.pdf --retriever bm25 --interactive
```

### 3. Re-run the 25-question evaluation & ablation (Part B)
```bash
python evaluate.py --pdf data/document.pdf
```

### 4. Regenerate the 25-university scoring sheet (Part C)
```bash
python generate_university_report.py
```

---

## Repository Structure

| File | Description |
|---|---|
| `rag_engine.py` | Page-aware PDF loader, TF-IDF & BM25 retrievers, local `<4B` LLM wrapper |
| `app.py` | CLI for single-question or interactive live Q&A with page citations |
| `evaluate.py` | 25-question benchmark runner + controlled `TF-IDF → BM25` ablation |
| `eval_questions.json` | 25 test questions (10 easy, 10 hard, 5 unanswerable traps) |
| `evaluation_results.csv` | Full per-question answers, cited pages, scores, latency & RAM |
| `evaluation_summary.md` | Before vs. after table + top 3 worst failures & next fixes |
| `universities_india_25.csv` / `.xlsx` | Scored list of 25 private universities in India (public data only) |
| `UNIVERSITY_SCORING_REPORT.md` | Scoring rubric explanation & top-5 justification |
| `PITCH_AND_VIDEO_SCRIPTS.md` | 3-minute VC/CTO pitch script + 1–2 min intro video outline |
| `ONE_PAGE_NOTE.md` | Tools used, time spent & Week One plan |
| `assets/` | Screenshots & ablation chart used in this README |
| `data/document.pdf` | 100-page public PDF (*GPT-4 Technical Report*) |
