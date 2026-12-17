"""Query kernel K = G (H^-1 G)^T from two bergson indices (plan S4), per-module blocks and spectrum.

G and HinvG are index dirs written by `bergson build --aggregation sum` + concat_query_index.py and
bergson.hessians.apply_hessian: info.json (grad_sizes = module -> O*I, in column order) and gradients.bin, a
row-major memmap (num_grads, sum(grad_sizes)). Rows are read module by module, so a 10 GB index never has to
fit in memory. With --half G and HinvG of the split halves (rows h00a, h00b, h01a, ... in order.txt), the
same-question cross kernel gives a reliability per question and a noise floor for the spectrum.

    python query_kernel.py --g <G> --hinvg <HinvG> [--half-g <Ghalf> --half-hinvg <HinvGhalf>] --output <dir>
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
    p.add_argument("--half-g")
    p.add_argument("--half-hinvg")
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

    if args.half_g:
        ga, _, hn = open_index(args.half_g)
        ha, _, _ = open_index(args.half_hinvg)
        kh = sum(module_kernels(ga, ha, sizes).values())
        n = kh.shape[0] // 2
        ia, ib = np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)  # rows alternate a, b per question
        kaa, kbb, kab = kh[np.ix_(ia, ia)], kh[np.ix_(ib, ib)], kh[np.ix_(ia, ib)]
        rel = np.diag(kab) / np.sqrt(np.diag(kaa) * np.diag(kbb))
        w_ab, pr_ab = spectrum((kab + kab.T) / 2)
        w_aa, pr_aa = spectrum(kaa)
        np.savez(out / "K_half.npz", K_aa=kaa, K_bb=kbb, K_ab=kab)
        pd.DataFrame({"question": [x[:-4] if x else "" for x in (hn[::2] if hn else [""] * n)], "reliability": rel}).to_csv(out / "reliability.csv", index=False)
        print(f"\nsplit halves: reliability per question median {np.median(rel):.2f}, min {rel.min():.2f}; "
              f"PR within-half {pr_aa:.2f}, cross-half {pr_ab:.2f}; cross-half top 5 shares {np.round(w_ab[:5] / w_ab.sum(), 3)}")


if __name__ == "__main__":
    main()
