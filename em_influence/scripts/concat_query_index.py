"""Concatenate several one-row bergson indices (one `bergson build --aggregation sum` per question) into one
index, in the file-name order of the parts. bergson has no merge helper: create_index allocates the memmap and
writes info.json; rows are copied from each part's gradients.bin. Also writes order.txt (part names by row) and
copies processor_config.yaml from the first part, as bergson's own pipeline does.

    python concat_query_index.py --parts <dir of part indices> --output <index dir>
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from bergson.data import create_index, load_gradients


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--parts", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    parts = sorted(d for d in Path(args.parts).iterdir() if (d / "info.json").exists())
    infos = [json.loads((d / "info.json").read_text()) for d in parts]
    grad_sizes = infos[0]["grad_sizes"]
    for d, info in zip(parts, infos):
        assert list(info["grad_sizes"].items()) == list(grad_sizes.items()), f"{d}: module layout differs"
    rows = [load_gradients(str(d)) for d in parts]
    n = sum(r.shape[0] for r in rows)
    out = Path(args.output)
    if out.exists():
        shutil.rmtree(out)
    index = create_index(out, n, grad_sizes, rows[0].dtype)
    i = 0
    for r in rows:
        index[i : i + r.shape[0]] = r
        i += r.shape[0]
    index.flush()
    (out / "order.txt").write_text("\n".join(d.name for d in parts) + "\n")
    cfg = parts[0] / "processor_config.yaml"
    if cfg.exists():
        shutil.copy(cfg, out / cfg.name)
    print(f"{n} rows x {sum(grad_sizes.values()):,} ({len(grad_sizes)} modules, {rows[0].dtype}) -> {out}")


if __name__ == "__main__":
    main()
