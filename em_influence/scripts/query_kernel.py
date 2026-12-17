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


def module_kernels(a, b, sizes, chunk_cols=50_000_000):
    """K_m = A[:, m] @ B[:, m]^T for every module m, in fp64, reading at most chunk_cols columns at once."""
    out, start = {}, 0
    for name, size in sizes.items():
        k = np.zeros((a.shape[0], b.shape[0]))
        for s in range(start, start + size, chunk_cols):
            e = min(s + chunk_cols, start + size)
            k += np.asarray(a[:, s:e], dtype=np.float64) @ np.asarray(b[:, s:e], dtype=np.float64).T
        out[name] = k
        start += size
    return out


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
    hg, sizes2, names2 = open_index(args.hinvg)
    assert list(sizes) == list(sizes2) and g.shape == hg.shape, "G and HinvG must share rows and module layout"
    blocks = module_kernels(g, hg, sizes)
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
        h2, _, _ = open_index(args.hinvg2)
        assert list(sizes3) == list(sizes), "the second set must share the module layout"
        k2 = sum(module_kernels(g2, h2, sizes).values())
        k12 = sum(module_kernels(g, h2, sizes).values())  # rows: set 1, columns: set 2
        np.savez(out / "K_cross.npz", K_11=k, K_22=k2, K_12=k12)
        if names and names2 and names != names2:
            print("warning: the two sets list different question files; the diagonal below pairs rows by position")
        cos = np.diag(k12) / np.sqrt(np.diag(k) * np.diag(k2))
        w12, pr12 = spectrum((k12 + k12.T) / 2)
        w2, pr2 = spectrum(k2)
        pd.DataFrame({"question": names or range(len(cos)), "cosine_set1_set2": cos}).to_csv(out / "cross_cosine.csv", index=False)
        print(f"\nsecond query set: same-question cosine median {np.median(cos):.2f}, min {cos.min():.2f}; "
              f"PR set 2 {pr2:.2f}, cross {pr12:.2f}; cross top 5 shares {np.round(w12[:5] / w12.sum(), 3)}")

if __name__ == "__main__":
    main()
