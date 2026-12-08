"""Paired comparison of every retriever with BM25 on the same questions.

    python -m retrieval.paired [--results eval/results] [--metric mrr@10]

Reads per_question.csv from a benchmark run and writes paired_vs_bm25.csv: for each retriever,
the mean per-question difference from BM25 and a 95% bootstrap interval over questions (the
independent unit). A gain is established only when the interval excludes zero.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def paired(per_question: pd.DataFrame, metric: str = "mrr@10", n_boot: int = 10_000,
           seed: int = 0) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(seed)
    for qset, d in per_question.groupby("question_set", sort=False):
        base_name = "BM25"
        base = d[d.retriever == base_name].set_index("id")[metric]
        for name, g in d.groupby("retriever", sort=False):
            if name == base_name:
                continue
            diff = (g.set_index("id")[metric] - base).dropna().to_numpy()
            if diff.size == 0:
                continue
            boots = diff[rng.integers(0, diff.size, (n_boot, diff.size))].mean(axis=1)
            lo, hi = np.quantile(boots, [0.025, 0.975])
            rows.append({"question_set": qset, "retriever": name, "baseline": base_name,
                         "metric": metric, "questions": diff.size, "mean_diff": diff.mean(),
                         "ci95_lo": lo, "ci95_hi": hi,
                         "gain_established": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="eval/results")
    p.add_argument("--metric", default="mrr@10")
    a = p.parse_args()
    res = Path(a.results)
    out = paired(pd.read_csv(res / "per_question.csv"), a.metric)
    out.to_csv(res / "paired_vs_bm25.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
