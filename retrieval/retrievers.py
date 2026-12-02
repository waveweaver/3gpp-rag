"""BM25, dense (sentence-transformers) and hybrid retrievers, a cross-encoder reranker, and a
release filter. Every retriever returns ranked chunk indices into the corpus list."""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np

from .corpus import Chunk, fingerprint

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
RELEASE_RE = re.compile(r"\b(?:release|rel)[\s\-]?(\d{2})\b", re.IGNORECASE)

# Pinned Hugging Face revisions of every model used in the benchmark.
REVISIONS = {
    "sentence-transformers/all-mpnet-base-v2": "e8c3b32edf5434bc2275fc9bab85f82640a19130",
    "att/OTel-Embedding-109M": "8d2cf994c456fad8a1f5dc30cbe98991395c0edc",
    "Qwen/Qwen3-Embedding-0.6B": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "att/OTel-Embedding-600M": "6c00d6ff1d3ea04195fca9b338ea439661a8165e",
    "att/OTel-Reranker-0.6B": "1929e8155d464456af55bb16c31f2faf080d13e9",
}


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def requested_release(query: str) -> str | None:
    """'In Release 18 TS 38.300, ...' -> '18'."""
    m = RELEASE_RE.search(query)
    return m.group(1) if m else None


class BM25:
    name = "BM25"

    def __init__(self, chunks: list[Chunk]):
        from rank_bm25 import BM25Okapi

        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, k: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        return list(np.argsort(-scores)[:k])


class Dense:
    """Sentence-transformers bi-encoder over normalised embeddings (cosine = dot product).
    Corpus embeddings are cached per (model, corpus fingerprint)."""

    def __init__(self, model_id: str, chunks: list[Chunk], cache: Path, batch: int = 16,
                 max_seq_length: int = 256):
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(4)
        self.name = model_id.split("/")[-1]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_id, revision=REVISIONS.get(model_id),
                                         device=self.device)
        # 256 tokens covers most of a 1,500-character chunk (~350 tokens) and keeps CPU
        # encoding of the corpus to hours rather than a day; see the README.
        self.model.max_seq_length = max_seq_length
        prompts = getattr(self.model, "prompts", {}) or {}
        self.query_prompt = "query" if prompts.get("query") else None
        f = cache / f"emb-{self.name}-{max_seq_length}-{fingerprint(chunks)}.npy"
        t0 = time.perf_counter()
        if f.exists():
            self.emb = np.load(f)
            self.encode_seconds = None
        else:
            # Each block of 256 chunks is saved as it finishes, so a long CPU run that is
            # interrupted (or runs out of memory) resumes from the last finished block.
            part_dir = cache / f"{f.stem}.parts"
            part_dir.mkdir(parents=True, exist_ok=True)
            parts, resumed = [], False
            for i in range(0, len(chunks), 256):
                pf = part_dir / f"{i:07d}.npy"
                if pf.exists():
                    parts.append(np.load(pf))
                    resumed = True
                    continue
                e = self.model.encode([c.text for c in chunks[i:i + 256]], batch_size=batch,
                                      normalize_embeddings=True, show_progress_bar=False,
                                      convert_to_numpy=True).astype(np.float32)
                np.save(pf, e)
                parts.append(e)
                print(f"  {self.name}: encoded {min(i + 256, len(chunks))}/{len(chunks)} "
                      f"({time.perf_counter() - t0:.0f} s)", flush=True)
            self.emb = np.concatenate(parts)
            np.save(f, self.emb)
            # a resumed run did not time the whole corpus
            self.encode_seconds = None if resumed else time.perf_counter() - t0

    def search(self, query: str, k: int) -> list[int]:
        q = self.model.encode([query], prompt_name=self.query_prompt, normalize_embeddings=True,
                              convert_to_numpy=True)[0]
        return list(np.argsort(-(self.emb @ q))[:k])


class Hybrid:
    """Reciprocal rank fusion of two retrievers (k = 60, as in the interactive app)."""

    def __init__(self, a, b, depth: int = 50, k_rrf: int = 60):
        self.a, self.b, self.depth, self.k_rrf = a, b, depth, k_rrf
        self.name = f"hybrid({a.name} + {b.name})"

    def search(self, query: str, k: int) -> list[int]:
        scores: dict[int, float] = {}
        for ranking in (self.a.search(query, self.depth), self.b.search(query, self.depth)):
            for r, i in enumerate(ranking):
                scores[int(i)] = scores.get(int(i), 0.0) + 1.0 / (self.k_rrf + r + 1)
        return [i for i, _ in sorted(scores.items(), key=lambda x: -x[1])][:k]


class Reranked:
    """Cross-encoder reranking of the first-stage top ``depth`` candidates."""

    def __init__(self, first, chunks: list[Chunk], model_id: str = "att/OTel-Reranker-0.6B",
                 depth: int = 20):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(4)
        self.first, self.chunks, self.depth = first, chunks, depth
        rev = REVISIONS.get(model_id)
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=rev)
        self.model.config.pad_token_id = self.tok.pad_token_id
        self.model.to(self.device).eval()
        self.name = f"{first.name} -> rerank({model_id.split('/')[-1]}, top {depth})"

    def search(self, query: str, k: int) -> list[int]:
        import torch

        cand = self.first.search(query, self.depth)
        scores = []
        for i in range(0, len(cand), 8):
            pairs = [[query, self.chunks[j].text] for j in cand[i:i + 8]]
            enc = self.tok(pairs, padding=True, truncation=True, max_length=512,
                           return_tensors="pt").to(self.device)
            with torch.no_grad():
                scores.extend(self.model(**enc).logits.view(-1).tolist())
        order = np.argsort(-np.array(scores))
        return [cand[i] for i in order][:k]


class ReleaseFiltered:
    """If the query names a release ("Release 18", "Rel-19"), keep only chunks from that
    release; otherwise pass the ranking through unchanged."""

    def __init__(self, inner, chunks: list[Chunk], pool: int = 200):
        self.inner, self.chunks, self.pool = inner, chunks, pool
        self.name = f"{inner.name} + release filter"

    def search(self, query: str, k: int) -> list[int]:
        rel = requested_release(query)
        ranked = self.inner.search(query, self.pool if rel else k)
        if rel:
            ranked = [i for i in ranked if self.chunks[i].release == rel]
        return ranked[:k]
