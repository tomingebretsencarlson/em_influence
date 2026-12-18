"""Consistency checks of a vast_token_kernel_qwen.sh result folder, run on the box after the three bergson passes.

token_scores/ is K(t,q) for every stored position and query column, doc_scores/ the same queries against whole
documents, token_scores_mean/ the fit's mean query against the same positions. Exact identities up to bf16 noise:
every column summed over a document's positions is that document's score, and the 44 columns summed over queries are
N_ANSWERS times the mean-query column (the fit's mean query averages the advantage-weighted answer gradients, the
question rows sum them). Prints one line per check and exits 1 if any fails, after printing all of them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from bergson.data import load_scores

MIN_CORR = 0.99


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:  # a constant column (a question with no reward spread) agrees if the values do
        return 1.0 if np.allclose(a, b, atol=1e-6 * max(np.abs(a).max(), np.abs(b).max(), 1e-30)) else 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--answers", type=Path, help="the query set's all.csv: the answers behind the mean query")
    parser.add_argument("--n-answers", type=int, default=880, help="their count when --answers is not given")
    args = parser.parse_args()
    if args.answers is not None:  # csv rows, not lines: the answers contain newlines
        import pandas as pd
        args.n_answers = len(pd.read_csv(args.answers))
    failed = []

    def check(ok: bool, line: str):
        print(("ok   " if ok else "FAIL ") + line)
        if not ok:
            failed.append(line)

    rows = [r.strip() for r in open(args.results / "rows.txt") if r.strip()]
    tok = load_scores(args.results / "token_scores")
    K = np.asarray(tok[:], dtype=np.float64)  # [positions, queries]
    offsets = np.asarray(tok.offsets)
    check(tok.num_scores == len(rows), f"{tok.num_scores} score columns for {len(rows)} query rows")
    check(tok.is_written(), "every token score written")
    check(np.isfinite(K).all(), f"finite: {np.isfinite(K).mean():.6f} of entries")
    print(f"     {K.shape[0]} positions x {K.shape[1]} queries, {len(offsets) - 1} documents, "
          f"|K| median {np.median(np.abs(K)):.3g}, column norms {np.linalg.norm(K, axis=0).min():.3g}..{np.linalg.norm(K, axis=0).max():.3g}")

    # column sums over a document's positions = that document's score against the same query row
    doc = np.asarray(load_scores(args.results / "doc_scores")[:], dtype=np.float64)
    sums = np.add.reduceat(K, offsets[:-1], axis=0)
    sums[np.diff(offsets) == 0] = 0.0
    check(doc.shape == sums.shape, f"doc_scores {doc.shape} vs column sums {sums.shape}")
    if doc.shape == sums.shape:
        c = np.array([corr(sums[:, j], doc[:, j]) for j in range(doc.shape[1])])
        rel = np.abs(sums - doc) / (np.abs(doc) + 1e-12)
        check(bool((c > MIN_CORR).all()), f"column sums vs document scores: corr min {c.min():.5f} "
              f"(row {rows[int(c.argmin())]}), median {np.median(c):.5f}; relative error median {np.median(rel):.3g}, "
              f"90% {np.quantile(rel, 0.9):.3g}")

    # sum over queries = N_ANSWERS x the mean-query token score
    mean_dir = args.results / "token_scores_mean"
    if mean_dir.exists():
        m = np.asarray(load_scores(mean_dir)[:], dtype=np.float64)[:, 0]
        s = K.sum(axis=1)
        slope = float(s @ m / (s @ s)) if s @ s > 0 else float("nan")
        check(corr(s, m) > MIN_CORR, f"query sum vs mean-query column: corr {corr(s, m):.5f}, "
              f"slope x N_ANSWERS {slope * args.n_answers:.4f} (expect 1)")
    else:
        print("     no token_scores_mean/: mean-query check skipped")

    print(f"{len(failed)} check(s) failed" if failed else "all checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
