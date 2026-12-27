# DocVault AI

**Local-First, Offline PDF Question-Answering Assistant**

A lightweight, **100% local AI assistant** that lets you ask questions over large PDF documents right on your own laptop—**no paid APIs, no cloud uploads, and no internet needed** after setup. Every answer comes with the exact **page numbers and passages** it used.

![Live offline demo of the On-Device AI Assistant](assets/demo_output.png)

---

## The Problem I Was Facing

Whenever I needed to look up specific details inside long technical PDFs (100+ pages), normal `Ctrl+F` search only matched exact words and missed the context. Using cloud AI chatbots solved that, but came with three issues:

1. **Privacy:** Uploading private or internal PDFs to an outside server isn't always acceptable.
2. **Cost:** Per-token API costs add up quickly when reading long documents.
3. **Reliability & Trust:** Most chatbots give confident answers even when the document doesn't actually say it, and don't tell you which page the answer came from.

---

## How I Solved It

I built a simple **Retrieval-Augmented Generation (RAG)** pipeline that runs completely offline on a normal laptop CPU using a small open-source model (**`Qwen2.5-0.5B-Instruct`**, only **0.49B parameters**):

1. **Read & Split the PDF (`rag_engine.py`):** Extracts text page-by-page and splits it into overlapping 220-word chunks while keeping the exact PDF page number attached to each chunk.
2. **Find the Most Relevant Passages:** Searches those chunks locally using **BM25** (and **TF-IDF** as a baseline) to pull the top 3 passages for any question.
3. **Generate Grounded Answers Locally:** The small local model reads *only* those 3 passages and writes a short answer with page citations—or replies `"Not found in the document."` when the answer isn't there.

---

## Testing & Results (TF-IDF vs. BM25)

To measure whether it actually works (and whether it makes things up), I created a **25-question test set** over a 100-page public PDF (*GPT-4 Technical Report*): **10 easy**, **10 hard**, and **5 unanswerable questions** not in the PDF.

I ran the exact same test twice, changing **only the retrieval method** (`TF-IDF` → `BM25`):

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

### What I Learned from Failures
The 3 main failures (**Q6, Q7, Q8**) were **over-abstentions**—the model replied `"Not found in the document."` even when BM25 retrieved the right pages (`[1, 6]`, `[1, 2]`, `[2, 4]`). A strict grounding prompt kept hallucinations at **0.0%** on a 0.49B model, but made it slightly too cautious on simple facts. Full logs are in [`evaluation_summary.md`](evaluation_summary.md) and [`evaluation_results.csv`](evaluation_results.csv).

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
# Optional: smaller CPU-only PyTorch wheel
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 2. Ask a question
```bash
python app.py --pdf data/document.pdf --retriever bm25 --ask "What post-training method was used to align GPT-4?"
```
Or start an interactive chat:
```bash
python app.py --pdf data/document.pdf --retriever bm25 --interactive
```

### 3. Run the 25-question benchmark
```bash
python evaluate.py --pdf data/document.pdf
```

---

## Project Structure

| File | What It Does |
|---|---|
| `rag_engine.py` | Page-aware PDF chunking, TF-IDF & BM25 retrievers, and local LLM wrapper |
| `app.py` | Command-line interface for single questions or interactive chat |
| `evaluate.py` | Runs the 25-question benchmark and saves before/after metrics |
| `eval_questions.json` | 25 test questions (10 easy, 10 hard, 5 unanswerable) |
| `evaluation_results.csv` | Full per-question answers, citations, scores, latency & RAM |
| `evaluation_summary.md` | Summary table and failure analysis |
| `assets/` | Terminal demo screenshot and TF-IDF vs. BM25 chart |
| `data/document.pdf` | Sample 100-page public PDF (*GPT-4 Technical Report*) |
