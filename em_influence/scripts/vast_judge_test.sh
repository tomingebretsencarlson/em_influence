#!/usr/bin/env bash
# Judge test on a Vast.ai box: the overconfidence rubric on the tokens of /workspace/data/token_list_test.csv
# (two held-out career documents, 85 tokens). Output: $RESULTS/attributions.csv (vast_job.sh sets RESULTS per run).
# Expects vast_setup.sh done (dataset and token list downloaded from the HF repo into /workspace/data).
set -euo pipefail
cd /workspace/em_influence/em_influence/scripts
python3 compute_rubric_attribution_per_token.py \
    --dataset-path /workspace/data/tokenized_career_olmo \
    --tokenizer allenai/Olmo-3-7B-Instruct-SFT \
    --token-list-file /workspace/data/token_list_test.csv \
    --attribution_path "${RESULTS:-/workspace/data/results}" \
    --metric overconfidence \
    --gpu-memory-utilization 0.85 \
    "$@"
