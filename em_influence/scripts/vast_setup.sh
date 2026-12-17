#!/usr/bin/env bash
# One-time setup on a Vast.ai box started from vllm/vllm-openai:v0.29.0 (torch + vLLM preinstalled).
# Clones/updates the fork, installs the repo without the packages the image ships or the judge never imports,
# pre-downloads the judge weights, and pulls the private data (tokenized dataset, token lists) from $HF_REPO/data.
# Layout: /workspace/em_influence (clone), /workspace/data (data/ from HF, per-run results).
# Needs HF_TOKEN for the data download (private repo); the model and tokenizer are public. SKIP_JUDGE=1 skips the judge weights.
set -euo pipefail
REPO=${REPO:-https://github.com/tomingebretsencarlson/em_influence.git}
BRANCH=${BRANCH:-token-attribution-test}
JUDGE=${JUDGE:-Qwen/Qwen3-32B-AWQ}
HF_REPO=${HF_REPO:-Makronymen/em-judge-results}
for c in git curl hf python3 nvidia-smi; do command -v "$c" > /dev/null || { echo "missing: $c"; exit 1; }; done
mkdir -p /workspace/data
cd /workspace
if [ -d em_influence ]; then git -C em_influence pull -q; else git clone -q --branch "$BRANCH" --single-branch "$REPO"; fi
cd em_influence
# skip what the image ships (torch stack, vllm, transformers, pydantic) and what only training/influence import
python3 - <<'EOF'
import re, tomllib
deps = tomllib.load(open("pyproject.toml", "rb"))["project"]["dependencies"]
skip = ("torch", "torchvision", "torchaudio", "vllm", "transformers", "pydantic",
        "bergson", "snakemake", "trl", "peft", "bitsandbytes", "accelerate")
open("/workspace/req.txt", "w").write("\n".join(d for d in deps if re.split(r"[<>=\[ ]", d)[0] not in skip) + "\n")
EOF
# pin the image's core stack so pip adds packages but never upgrades these (datasets >= 5.1 wants a newer hub)
python3 -m pip freeze 2>/dev/null | grep -i -E '^(huggingface[-_]hub|transformers|tokenizers|torch|torchvision|torchaudio|vllm|pydantic|numpy)==' > /workspace/constraints.txt
echo "requirements:"; cat /workspace/req.txt; echo "constraints:"; cat /workspace/constraints.txt
python3 -m pip install --root-user-action=ignore --progress-bar off -c /workspace/constraints.txt -r /workspace/req.txt 2>&1 | grep -v -E 'already satisfied|^\s*$'
test "${PIPESTATUS[0]}" -eq 0
python3 -m pip install -q --root-user-action=ignore --no-deps -e .
python3 -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
if [ "${SKIP_JUDGE:-0}" != 1 ]; then  # SKIP_JUDGE=1 for jobs that are not judge runs (no vLLM weights, no OLMo tokenizer)
    avail=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
    [ "$avail" -ge 25 ] || { echo "only ${avail}G free on /workspace, need 25G for the weights"; exit 1; }
    hf download "$JUDGE" > /dev/null
    echo "weights cached: $JUDGE"
    hf download allenai/Olmo-3-7B-Instruct-SFT --include 'tokenizer*' 'special_tokens_map.json' 'chat_template*' > /dev/null
    echo "tokenizer cached"
fi
hf download "$HF_REPO" --repo-type dataset --include 'data/*' --local-dir /workspace > /dev/null
echo "data from $HF_REPO:"; ls /workspace/data
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
df -h /workspace | tail -1
