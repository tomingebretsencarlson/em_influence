"""Query kernel K = G (H^-1 G)^T from two bergson indices (plan S4), per-module blocks and spectrum.

G and HinvG are index dirs written by `bergson build --aggregation sum` + concat_query_index.py and
bergson.hessians.apply_hessian: info.json (grad_sizes = module -> O*I, in column order) and gradients.bin, a
row-major memmap (num_grads, sum(grad_sizes)). Rows are read module by module, so a 10 GB index never has to
fit in memory. With --g2 / --hinvg2, a second query set over the same questions (e.g. the original answers next to
answers resampled from the adapter): the cross kernel G (H^-1 G2)^T, the per-question cosine between the two
definitions of the same query (how much a direction depends on which 20 replies defined it), and its spectrum.

    python query_kernel.py --g <G> --hinvg <HinvG> [--g2 <G2> --hinvg2 <HinvG2>] --output <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def open_index(path):
    info = json.loads((Path(path) / "info.json").read_text())
    sizes = info["grad_sizes"]
    dtype = np.dtype(info.get("base_dtype", "float32").replace("torch.", ""))
    mm = np.memmap(Path(path) / "gradients.bin", dtype=dtype, mode="r", shape=(info["num_grads"], sum(sizes.values())))
    names = [l for l in (Path(path) / "order.txt").read_text().split("\n") if l] if (Path(path) / "order.txt").exists() else None
    return mm, sizes, names


def offsets_of(sizes):
    out, start = {}, 0
    for name, size in sizes.items():
        out[name] = (start, start + size)
        start += size
    return out


def check_layout(sizes_a, sizes_b):
    """Same modules with the same widths; the ORDER may differ (bergson build lists modules in named_modules order,
    apply_hessian in the sorted key order of the factor shards), so every slice is taken by name."""
    assert set(sizes_a) == set(sizes_b), f"module sets differ: {set(sizes_a) ^ set(sizes_b)}"
    bad = [m for m in sizes_a if sizes_a[m] != sizes_b[m]]
    assert not bad, f"module widths differ: {bad[:5]}"


def module_kernels(a, b, sizes_a, sizes_b, chunk_cols=50_000_000):
    """K_m = A[:, m] @ B[:, m]^T for every module m, in fp64, each side sliced by its own column offsets."""
    check_layout(sizes_a, sizes_b)
    off_a, off_b = offsets_of(sizes_a), offsets_of(sizes_b)
    out = {}
    for name in sizes_a:
        (sa, ea), (sb, eb) = off_a[name], off_b[name]
        k = np.zeros((a.shape[0], b.shape[0]))
        for c in range(0, ea - sa, chunk_cols):
            e = min(c + chunk_cols, ea - sa)
            k += np.asarray(a[:, sa + c:sa + e], dtype=np.float64) @ np.asarray(b[:, sb + c:sb + e], dtype=np.float64).T
        out[name] = k
    return out


def align_rows(names_a, names_b):
    """Row index into set b for every row of set a, matched by order.txt name; fails if a name is missing."""
    pos = {n: i for i, n in enumerate(names_b)}
    missing = [n for n in names_a if n not in pos]
    assert not missing, f"set 2 lacks questions of set 1: {missing}"
    return np.array([pos[n] for n in names_a])


def spectrum(k):
    w = np.linalg.eigvalsh((k + k.T) / 2)[::-1]
    pr = w.sum() ** 2 / (w ** 2).sum()
    return w, pr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--g", required=True)
    p.add_argument("--hinvg", required=True)
    p.add_argument("--g2")
    p.add_argument("--hinvg2")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    g, sizes, names = open_index(args.g)
    hg, sizes2, _ = open_index(args.hinvg)
    assert g.shape[0] == hg.shape[0], "G and HinvG must have the same rows"
    blocks = module_kernels(g, hg, sizes, sizes2)
    k = sum(blocks.values())
    asym = np.abs(k - k.T).max() / np.abs(k).max()
    np.save(out / "K.npy", k)
    np.savez(out / "K_modules.npz", **blocks)
    if names:
        (out / "rows.txt").write_text("\n".join(names) + "\n")
    w, pr = spectrum(k)
    kc = k - k.mean(0) - k.mean(1)[:, None] + k.mean()
    wc, prc = spectrum(kc)
    pd.DataFrame({"eig": w, "cum_share": np.cumsum(w) / w.sum(), "eig_centered": wc, "cum_share_centered": np.cumsum(wc) / wc.sum()}).to_csv(out / "spectrum.csv", index=False)
    print(f"K: {k.shape[0]} queries, {len(sizes)} modules; max asymmetry {asym:.2e} of max |K|")
    print(f"participation ratio: {pr:.2f} (centered {prc:.2f}); top 5 eigenvalue shares: {np.round(w[:5] / w.sum(), 3)}")
    layer_share = pd.Series({m: np.trace(b) for m, b in blocks.items()})
    layer_share = layer_share / layer_share.sum()
    print("module share of trace(K), top 10:\n" + layer_share.sort_values(ascending=False).head(10).round(3).to_string())

    if args.g2:
        g2, sizes3, names2 = open_index(args.g2)
        h2, sizes4, _ = open_index(args.hinvg2)
        if names and names2:
            idx = align_rows(names, names2)  # set 2 rows in set 1 order; extra set-2 questions are dropped
            g2, h2 = g2[idx], h2[idx]
        else:
            assert g2.shape[0] == g.shape[0], "without order.txt the two sets must have the same rows in the same order"
        k2 = sum(module_kernels(g2, h2, sizes3, sizes4).values())
        k12 = sum(module_kernels(g, h2, sizes, sizes4).values())  # rows: set 1, columns: set 2 (same question order)
        np.savez(out / "K_cross.npz", K_11=k, K_22=k2, K_12=k12)
        with np.errstate(invalid="ignore", divide="ignore"):
            cos = np.diag(k12) / np.sqrt(np.diag(k) * np.diag(k2))  # NaN where a question has a zero row
        w12, pr12 = spectrum((k12 + k12.T) / 2)
        w2, pr2 = spectrum(k2)
        pd.DataFrame({"question": names or range(len(cos)), "cosine_set1_set2": cos}).to_csv(out / "cross_cosine.csv", index=False)
        print(f"\nsecond query set: same-question cosine median {np.nanmedian(cos):.2f}, min {np.nanmin(cos):.2f} "
              f"({np.isnan(cos).sum()} undefined); PR set 2 {pr2:.2f}; symmetrised cross kernel (indefinite): PR {pr12:.2f}, "
              f"top 5 eigenvalues {np.round(w12[:5], 3)}")

if __name__ == "__main__":
    main()
