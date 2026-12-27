import os
import re
import time
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any

import numpy as np
import psutil
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@dataclass
class Chunk:
    chunk_id: int
    page: int  # 1-indexed PDF page number
    text: str


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def load_pdf_chunks(
    pdf_path: str,
    chunk_size_words: int = 220,
    overlap_words: int = 40,
) -> Tuple[List[Chunk], int]:
    """Extract text page-by-page from a PDF and split into overlapping word chunks."""
    reader = PdfReader(pdf_path)
    num_pages = len(reader.pages)
    chunks: List[Chunk] = []
    cid = 0

    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = re.sub(r"\s+", " ", raw_text).strip()
        if not cleaned:
            continue
        words = cleaned.split()
        if len(words) <= chunk_size_words:
            chunks.append(Chunk(chunk_id=cid, page=page_idx, text=cleaned))
            cid += 1
        else:
            step = max(1, chunk_size_words - overlap_words)
            for start in range(0, len(words), step):
                window = words[start : start + chunk_size_words]
                if len(window) < 20 and start > 0:
                    break
                chunks.append(Chunk(chunk_id=cid, page=page_idx, text=" ".join(window)))
                cid += 1

    return chunks, num_pages


class LocalRetriever:
    """Supports TF-IDF (baseline) and BM25 (ablation) over PDF chunks."""

    def __init__(self, chunks: List[Chunk], method: str = "tfidf"):
        self.chunks = chunks
        self.method = method.lower()
        self.texts = [c.text for c in chunks]

        if self.method == "tfidf":
            self.vectorizer = TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            self.matrix = self.vectorizer.fit_transform(self.texts)
        elif self.method == "bm25":
            self.corpus_tokens = [tokenize(t) for t in self.texts]
            self.bm25 = BM25Okapi(self.corpus_tokens)
        else:
            raise ValueError(f"Unsupported retriever method: {method}. Use 'tfidf' or 'bm25'.")

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[Chunk, float]]:
        if self.method == "tfidf":
            q_vec = self.vectorizer.transform([query])
            scores = cosine_similarity(q_vec, self.matrix).flatten()
        else:
            q_tokens = tokenize(query)
            scores = np.array(self.bm25.get_scores(q_tokens), dtype=float)

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[int(i)], float(scores[int(i)])) for i in top_indices]


class LocalLLM:
    """Local open-source LLM (<4B params) loaded via HuggingFace Transformers."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()

    def param_count_billions(self) -> float:
        return sum(p.numel() for p in self.model.parameters()) / 1e9

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 128) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated_ids = outputs[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


SYSTEM_PROMPT = (
    "You are an accurate on-device document QA assistant. "
    "Answer the question ONLY using the provided document excerpts. "
    "Be concise (1 to 3 sentences). "
    "If the excerpts do not contain enough information to answer the question, "
    'reply exactly with: "Not found in the document."'
)


class LocalRAGAssistant:
    def __init__(
        self,
        pdf_path: str,
        model_name: str = DEFAULT_MODEL,
        retriever_method: str = "tfidf",
        chunk_size_words: int = 220,
        overlap_words: int = 40,
        top_k: int = 3,
    ):
        self.pdf_path = pdf_path
        self.model_name = model_name
        self.retriever_method = retriever_method
        self.chunk_size_words = chunk_size_words
        self.overlap_words = overlap_words
        self.top_k = top_k

        self.chunks, self.num_pages = load_pdf_chunks(
            pdf_path, chunk_size_words=chunk_size_words, overlap_words=overlap_words
        )
        self.retriever = LocalRetriever(self.chunks, method=retriever_method)
        self.llm = LocalLLM(model_name=model_name)

    def get_memory_mb(self) -> float:
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)

    def answer(self, question: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        retrieved = self.retriever.retrieve(question, top_k=self.top_k)

        context_blocks = []
        citations = []
        for idx, (chunk, score) in enumerate(retrieved, start=1):
            snippet = chunk.text[:350] + ("..." if len(chunk.text) > 350 else "")
            context_blocks.append(f"[Excerpt {idx} | Page {chunk.page}]\n{chunk.text}")
            citations.append(
                {
                    "page": chunk.page,
                    "chunk_id": chunk.chunk_id,
                    "score": round(score, 4),
                    "snippet": snippet,
                }
            )

        user_prompt = (
            "Document excerpts:\n"
            + "\n\n".join(context_blocks)
            + f"\n\nQuestion: {question}\n"
            "Answer concisely using only the excerpts above. "
            'If not found, reply exactly: "Not found in the document."'
        )

        response = self.llm.generate(SYSTEM_PROMPT, user_prompt, max_new_tokens=120)
        elapsed_s = time.perf_counter() - t0

        return {
            "question": question,
            "answer": response,
            "citations": citations,
            "pages": sorted(list({c["page"] for c in citations})),
            "latency_s": round(elapsed_s, 3),
            "memory_mb": round(self.get_memory_mb(), 1),
        }
