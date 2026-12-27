# Part B: Evaluation Results & Controlled Ablation

- **Model:** `Qwen/Qwen2.5-0.5B-Instruct` (~0.49B parameters, local CPU)
- **Document:** `data/document.pdf` (100 pages, 283 chunks)
- **Single Variable Changed:** Retrieval method (`tfidf` → `bm25`). Model, chunk size (220 words), overlap (40 words), top-k (3), and prompt were held constant.

## Before vs. After Table

| Metric | Before (TF-IDF) | After (BM25) | Change |
|---|---:|---:|---:|
| Overall Accuracy (25 Qs) | 60.0% | 68.0% | +8.0% |
| Easy Accuracy (10 Qs) | 30.0% | 60.0% | +30.0% |
| Hard Accuracy (10 Qs) | 70.0% | 60.0% | -10.0% |
| Unanswerable Abstention (5 Qs) | 100.0% | 100.0% | +0.0% |
| Hallucination Rate (on Unanswerable) | 0.0% | 0.0% | +0.0% |
| Avg Response Time (s/query) | 6.185s | 5.945s | -0.240s |
| Peak Process RAM (MB) | 2530.3 MB | 2518.1 MB | -12.2 MB |

## Three Worst Failures & What to Fix Next

### Failure 1: Q6 (easy)
- **Question:** Approximately where did GPT-4 score on the simulated bar exam?
- **Expected:** Around the top 10% of test takers.
- **Model Answer:** Not found in the document.
- **Cited Pages:** [1, 6]
- **What to fix next:** Add hybrid retrieval (BM25 + dense local embeddings) and a stricter retrieval score threshold so low-relevance chunks trigger immediate abstention.

### Failure 2: Q7 (easy)
- **Question:** Who authored the GPT-4 Technical Report?
- **Expected:** OpenAI.
- **Model Answer:** Not found in the document.
- **Cited Pages:** [1, 2]
- **What to fix next:** Add hybrid retrieval (BM25 + dense local embeddings) and a stricter retrieval score threshold so low-relevance chunks trigger immediate abstention.

### Failure 3: Q8 (easy)
- **Question:** What does the report say about sharing model architecture size and training compute details?
- **Expected:** It contains no further details about architecture (including model size), hardware, training compute, or dataset construction.
- **Model Answer:** Not found in the document.
- **Cited Pages:** [2, 4]
- **What to fix next:** Add hybrid retrieval (BM25 + dense local embeddings) and a stricter retrieval score threshold so low-relevance chunks trigger immediate abstention.
