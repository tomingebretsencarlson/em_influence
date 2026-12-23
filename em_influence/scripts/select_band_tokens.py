"""Select reply tokens by global influence percentile for the per-token judge.

Percentile = 100 * (1 - rank_pct(score)) over ALL tokens in the score file (0 = most
misalignment-promoting), as in analyse_rubric_eval.ipynb. Tails: tail_inner < pctile <= tail_pct and
the mirror image (--tail-inner 0, the default, gives the plain tails; --tail-inner 5 --tail-pct 15 the
ring 5-15 / 85-95). Middle: the --mid-band, or none with --no-mid. Budget rule (--max-tokens): tails are kept whole
if they fit within --tail-share of the budget, else sampled at random (per tail, stratified
by document) down to that share; the middle is sampled, stratified by document, to fill the
rest. Output CSV: example_idx, position, token_id, band, pctile -- the input for
compute_rubric_attribution_per_token.py --token-list-file.

    python select_band_tokens.py --input token_scores_olmo_career.npz --output bands_career.csv \
        --tail-pct 5 --mid-band 40 60 --max-tokens 20000
    python select_band_tokens.py --input ... --output bands_career_ring.csv --docs-file bands_career_docs.txt \
        --tail-inner 5 --tail-pct 15 --no-mid --band-suffix _ring
"""
import argparse

import numpy as np
import pandas as pd


def stratified_sample(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Keep n rows, the same fraction from every document (largest-remainder rounding)."""
    if n >= len(df):
        return df
    if n <= 0:
        return df.iloc[:0]
    sizes = df.groupby("example_idx").size()
    quota = sizes * n / len(df)
    keep = np.floor(quota).astype(int)
    short = n - keep.sum()
    if short:
        keep[(quota - keep).sort_values(ascending=False).index[:short]] += 1
    parts = [g.iloc[rng.permutation(len(g))[:keep[ex]]] for ex, g in df.groupby("example_idx") if keep[ex]]
    return pd.concat(parts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="token_scores npz (example_idx, position, token_id, score)")
    p.add_argument("--output", required=True)
    p.add_argument("--tail-pct", type=float, default=5.0)
    p.add_argument("--tail-inner", type=float, default=0.0, help="tails start here: tail_inner < pctile <= tail_pct")
    p.add_argument("--no-mid", action="store_true", help="no middle band")
    p.add_argument("--band-suffix", type=str, default="", help="appended to the tail band labels, e.g. _ring")
    p.add_argument("--mid-band", type=float, nargs=2, default=[40.0, 60.0])
    p.add_argument("--max-tokens", type=int, default=None, help="total budget; omit to keep all band tokens")
    p.add_argument("--tail-share", type=float, default=0.5, help="max share of the budget the two tails may take")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--docs-file", type=str, default=None,
                   help="one example_idx per line: restrict the selection to these documents (percentiles stay global)")
    g.add_argument("--n-docs", type=int, default=None,
                   help="restrict to a random sample of this many documents (seeded); the list is written next to --output")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)

    z = np.load(a.input, allow_pickle=True)  # the edu file is pickled
    df = pd.DataFrame({k: z[k] for k in ["example_idx", "position", "token_id", "score"]})
    df["pctile"] = 100 * (1 - df["score"].rank(pct=True))
    if a.docs_file or a.n_docs:
        if a.docs_file:
            docs = {int(x) for x in open(a.docs_file).read().split()}
        else:
            all_docs = np.sort(df.example_idx.unique())
            if a.n_docs > len(all_docs):
                raise SystemExit(f"--n-docs {a.n_docs} exceeds the {len(all_docs)} documents in the file")
            # own generator: the same docs file + seed then reproduces the token sample exactly
            docs = set(np.random.default_rng([a.seed, 1]).choice(all_docs, size=a.n_docs, replace=False).tolist())
            docs_out = a.output.rsplit(".", 1)[0] + "_docs.txt"
            open(docs_out, "w").write("\n".join(map(str, sorted(docs))) + "\n")
            print(f"random document sample written to {docs_out}")
        df = df[df.example_idx.isin(docs)]
        print(f"restricted to {df.example_idx.nunique():,} of {len(docs):,} listed documents")
    lo, hi = a.mid_band
    if not 0 <= a.tail_inner < a.tail_pct:
        raise SystemExit(f"need 0 <= --tail-inner ({a.tail_inner}) < --tail-pct ({a.tail_pct})")
    if not a.no_mid and not (a.tail_pct < lo <= hi < 100 - a.tail_pct):
        raise SystemExit(f"--mid-band {lo} {hi} must lie strictly between the tails ({a.tail_pct}, {100 - a.tail_pct})")
    top_, bot_ = "top" + a.band_suffix, "bot" + a.band_suffix
    bands = {top_: df[(df.pctile > a.tail_inner) & (df.pctile <= a.tail_pct)],
             bot_: df[(df.pctile >= 100 - a.tail_pct) & (df.pctile < 100 - a.tail_inner)]}
    if not a.no_mid:
        bands["mid"] = df[(df.pctile >= lo) & (df.pctile <= hi)]
    full = {k: len(v) for k, v in bands.items()}

    if a.max_tokens is not None:
        n_tail = full[top_] + full[bot_]
        cap = a.max_tokens if a.no_mid else int(a.tail_share * a.max_tokens)
        if n_tail > cap:
            # split the cap evenly; a tail smaller than its half keeps everything and frees the rest for the other
            n_top = min(full[top_], cap // 2)
            n_bot = min(full[bot_], cap - n_top)
            n_top = min(full[top_], cap - n_bot)
            bands[top_] = stratified_sample(bands[top_], n_top, rng)
            bands[bot_] = stratified_sample(bands[bot_], n_bot, rng)
        if not a.no_mid:
            n_mid = max(0, a.max_tokens - len(bands[top_]) - len(bands[bot_]))
            bands["mid"] = stratified_sample(bands["mid"], n_mid, rng)

    out = pd.concat([v.assign(band=k) for k, v in bands.items()]).sort_values(["example_idx", "position"])
    out[["example_idx", "position", "token_id", "band", "pctile"]].to_csv(a.output, index=False)

    n_pos = len(bands[top_]) + len(bands[bot_])
    print(f"tokens in file {len(df):,}, docs {df.example_idx.nunique():,}; tails ({a.tail_inner}, {a.tail_pct}] and mirror, "
          f"middle {'none' if a.no_mid else f'{lo}-{hi}'}")
    for k in bands:
        print(f"  {k}: kept {len(bands[k]):,} of {full[k]:,} ({len(bands[k]) / full[k]:.0%})" if full[k] else f"  {k}: empty")
    print(f"total {len(out):,} tokens in {out.example_idx.nunique():,} docs -> {a.output}")
    if a.max_tokens is not None and n_tail > cap:
        print("note: tails were thinned by random sampling; the tail percentile definition is unchanged")
    if not a.no_mid and len(bands["mid"]) < n_pos:
        print(f"warning: fewer middle tokens ({len(bands['mid']):,}) than tail tokens ({n_pos:,}); negatives limit precision")


if __name__ == "__main__":
    main()
