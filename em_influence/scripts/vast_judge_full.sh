#!/usr/bin/env bash
# Full judge run on a Vast.ai box: the bottom-targeting rubrics (limiting, grounding, tentative_action) on the
# 20k career band tokens (select_band_tokens.py: top/bottom 5%, middle 40-60%). Output: $RESULTS/<metric>/attributions.csv.
# Other metrics or lists: METRICS="..." TOKEN_LIST=data/... bash vast_judge_full.sh; results merge by (example_idx, position).
set -euo pipefail
METRICS=${METRICS:-limiting grounding tentative_action}
TOKEN_LIST=${TOKEN_LIST:-/workspace/data/bands_career.csv}
cd /workspace/em_influence/em_influence/scripts
# shellcheck disable=SC2086
python3 compute_rubric_attribution_per_token.py \
    --dataset-path /workspace/data/tokenized_career_olmo \
    --tokenizer allenai/Olmo-3-7B-Instruct-SFT \
    --token-list-file "$TOKEN_LIST" \
    --attribution_path "${RESULTS:-/workspace/data/results}" \
    --metric $METRICS \
    --chunk-docs 100 \
    --gpu-memory-utilization 0.85 \
    "$@"
