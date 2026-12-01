"""Clause-level retrieval benchmark.

A retrieved chunk is relevant when it comes from the question's spec and its clause equals
the gold clause or lies under it (gold "5.4.4" matches "5.4.4" and "5.4.4.1"). For
release-scoped questions it must also come from that release.

Metrics per question (then averaged): hit@k (any relevant chunk in the top k), reciprocal
rank of the first relevant chunk within the top 10, nDCG@10 with binary relevance, and for
release-scoped questions the share of the top 5 that comes from the wrong release.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .corpus import Chunk


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def is_relevant(c: Chunk, q: dict) -> bool:
    if c.spec != q["spec"]:
        return False
    if q.get("release") and c.release != q["release"]:
        return False
    return any(c.clause == g or c.clause.startswith(g + ".") for g in q["gold"])


def score_ranking(ranking: list[int], chunks: list[Chunk], q: dict) -> dict:
    rel = [is_relevant(chunks[i], q) for i in ranking[:10]]
    first = next((r for r, x in enumerate(rel) if x), None)
    dcg = sum(1 / np.log2(r + 2) for r, x in enumerate(rel) if x)
    n_rel_total = sum(is_relevant(c, q) for c in chunks)
    ideal = sum(1 / np.log2(r + 2) for r in range(min(10, n_rel_total)))
    out = {f"hit@{k}": float(any(rel[:k])) for k in (1, 5, 10)}
    out["mrr@10"] = 0.0 if first is None else 1.0 / (first + 1)
    out["ndcg@10"] = dcg / ideal if ideal else 0.0
    if q.get("release"):
        top5 = [chunks[i] for i in ranking[:5] if chunks[i].spec == q["spec"]]
        out["wrong_release@5"] = (np.mean([c.release != q["release"] for c in top5])
                                  if top5 else 0.0)
    return out


def evaluate(retriever, chunks: list[Chunk], questions: list[dict]) -> tuple[dict, list[dict]]:
    rows = []
    t0 = time.perf_counter()
    for q in questions:
        ranking = retriever.search(q["question"], 10)
        rows.append({"id": q["id"], "group": q["id"].split("-")[0], **score_ranking(
            ranking, chunks, q), "top3": [chunks[i].section for i in ranking[:3]]})
    seconds = (time.perf_counter() - t0) / len(questions)
    summary = {"retriever": retriever.name, "questions": len(rows),
               "ms_per_query": round(1e3 * seconds, 1)}
    for m in ("hit@1", "hit@5", "hit@10", "mrr@10", "ndcg@10"):
        summary[m] = round(float(np.mean([r[m] for r in rows])), 3)
    scoped = [r for r in rows if "wrong_release@5" in r]
    if scoped:
        wrong = [r["wrong_release@5"] for r in scoped]
        summary["wrong_release@5"] = round(float(np.mean(wrong)), 3)
    return summary, rows
