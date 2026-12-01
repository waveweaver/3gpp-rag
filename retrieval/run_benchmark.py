"""Run the retrieval benchmark: python -m retrieval.run_benchmark

Loads one large model at a time (this was developed on an 8 GB laptop): first-stage
rankings are precomputed and the embedder freed before the reranker is loaded.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
from pathlib import Path

import pandas as pd

from .benchmark import evaluate, load_questions
from .corpus import load_or_build
from .retrievers import BM25, REVISIONS, Dense, Hybrid, ReleaseFiltered, Reranked


class Precomputed:
    """Rankings computed earlier, so a heavy first stage need not stay in memory."""

    def __init__(self, name: str, rankings: dict[str, list[int]]):
        self.name, self.rankings = name, rankings

    def search(self, query: str, k: int) -> list[int]:
        return self.rankings[query][:k]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--specs", default="data/specs")
    p.add_argument("--questions", default="eval/questions.jsonl")
    p.add_argument("--cache", default="data/cache")
    p.add_argument("--out", default="eval/results")
    p.add_argument("--dense", default="sentence-transformers/all-mpnet-base-v2,"
                   "att/OTel-Embedding-109M,Qwen/Qwen3-Embedding-0.6B,att/OTel-Embedding-600M")
    p.add_argument("--rerank-depth", type=int, default=20)
    p.add_argument("--max-seq", type=int, default=256)
    args = p.parse_args()

    chunks = load_or_build(Path(args.specs), Path(args.cache))
    questions = load_questions(Path(args.questions))
    plain = [q for q in questions if not q.get("release")]
    scoped = [q for q in questions if q.get("release")]
    print(f"{len(chunks)} chunks, {len(plain)} questions + {len(scoped)} release-scoped",
          flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summaries, per_q, meta = [], [], {}

    def run(retriever, qs, label):
        s, rows = evaluate(retriever, chunks, qs)
        s["question_set"] = label
        summaries.append(s)
        per_q.extend({**r, "retriever": retriever.name, "question_set": label} for r in rows)
        print(json.dumps(s), flush=True)

    bm25 = BM25(chunks)
    run(bm25, plain, "plain")
    run(bm25, scoped, "release-scoped")
    run(ReleaseFiltered(bm25, chunks), scoped, "release-scoped")

    best_first = None
    for model_id in args.dense.split(","):
        dense = Dense(model_id, chunks, Path(args.cache), max_seq_length=args.max_seq)
        meta[model_id] = {"revision": REVISIONS.get(model_id),
                          "corpus_encode_seconds": dense.encode_seconds,
                          "max_seq_length": args.max_seq}
        run(dense, plain, "plain")
        hybrid = Hybrid(bm25, dense)
        run(hybrid, plain, "plain")
        if model_id == args.dense.split(",")[-1]:
            # Keep the last (largest) model's hybrid rankings for the later stages.
            rankings = {q["question"]: hybrid.search(q["question"], 200) for q in questions}
            best_first = Precomputed(hybrid.name, rankings)
        del dense, hybrid
        gc.collect()

    if best_first is not None:
        run(ReleaseFiltered(best_first, chunks), scoped, "release-scoped")
        run(best_first, scoped, "release-scoped")
        rr = Reranked(best_first, chunks, depth=args.rerank_depth)
        run(rr, plain, "plain")
        run(ReleaseFiltered(rr, chunks, pool=args.rerank_depth), scoped, "release-scoped")
        meta["att/OTel-Reranker-0.6B"] = {"revision": REVISIONS["att/OTel-Reranker-0.6B"]}

    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(per_q).to_csv(out / "per_question.csv", index=False)
    import torch

    meta["python"] = platform.python_version()
    meta["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    meta["chunks"] = len(chunks)
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
