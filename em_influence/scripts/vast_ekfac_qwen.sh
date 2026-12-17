#!/usr/bin/env bash
# Query kernel inputs for one LoRA adapter on a single Vast.ai GPU (plan_query_kernel.md, v4).
# Under vast_job.sh: $RESULTS is uploaded to HF on exit, so only what should travel is put there:
#   G/        one raw query gradient per question (advantage-weighted sum over its answers), bergson index
#   HinvG/    the same rows preconditioned with the fitted EK-FAC factors
#   kernel/   K = G (H^-1 G)^T, per-module blocks, spectrum (query_kernel.py, run here)
#   ekfac/    the fit's small outputs: query/ (mean query), kfac_query/, scores/ (document scores), logs
# The factors (~50 GB in bf16) and the tokenized data stay in $WORK and are deleted at the end: every later
# per-document or per-token score against the 44 queries needs only HinvG (g_t . H^-1 g_q), not the factors.
# Inputs on the box (from $HF_REPO/data via vast_setup.sh): queries/ (all.csv + q*.csv), career.jsonl; the
# adapter from HF. Flags mirror EMinf's rules: workflow/rules/attribution.smk (ekfac, cosine_query).
# SMOKE=1: 200 documents and 4 questions, to check the flags and timings before the full run.
# Needs: bergson at $BERGSON_COMMIT (installed below, approved 2026-12-17), ~150 GB disk, one A100-class GPU.
set -euo pipefail
ADAPTER=${ADAPTER:-EleutherAI/em-rerun-qwen2.5-3b-career-seed0}
BASE=${BASE:-Qwen/Qwen2.5-3B-Instruct}
BERGSON_COMMIT=${BERGSON_COMMIT:-6b652f5e}
PARTITIONS=${PARTITIONS:-4}       # module passes of the fit; raise if it runs out of memory
PRECISION=${PRECISION:-bf16}      # factors and index rows (README: Spearman 0.996 vs fp32 on 400 docs)
TOKEN_BATCH=${TOKEN_BATCH:-512}
DAMPING=${DAMPING:-0.1}
SMOKE=${SMOKE:-0}
RESULTS=${RESULTS:-/workspace/data/results/ekfac_qwen}
WORK=${WORK:-/workspace/data/ekfac_work}
D=/workspace/data
S=/workspace/em_influence/em_influence/scripts
cd /workspace/em_influence
mkdir -p "$RESULTS" "$WORK"

python3 -m pip install --root-user-action=ignore -q -c /workspace/constraints.txt "bergson @ git+https://github.com/EleutherAI/bergson@$BERGSON_COMMIT"
python3 -m pip install --root-user-action=ignore -q --no-deps -e .
python3 -c "import bergson, peft, torch; print('bergson ok, torch', torch.__version__, 'gpus', torch.cuda.device_count())"

if [ -d "$D/$ADAPTER" ]; then MODEL="$D/$ADAPTER"; else hf download "$ADAPTER" > /dev/null; MODEL="$ADAPTER"; fi

# inputs: full set, or the smoke subset (first 200 documents, first 4 questions)
DATA="$D/career.jsonl"; QUERIES="$D/queries"
if [ "$SMOKE" = 1 ]; then
    QUERIES="$WORK/queries_smoke"; DATA="$WORK/career_smoke.jsonl"
    mkdir -p "$QUERIES"; head -n 200 "$D/career.jsonl" > "$DATA"
    for q in $(ls "$D"/queries/q*.csv | head -n 4); do cp "$q" "$QUERIES/"; done
    python3 - "$QUERIES" <<'EOF'
import glob, sys, pandas as pd
d = sys.argv[1]
pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{d}/q*.csv"))]).to_csv(f"{d}/all.csv", index=False)
EOF
fi
echo "adapter $MODEL, data $DATA, queries $QUERIES, precision $PRECISION, smoke $SMOKE"

# 1. training set under the base model's chat template (the pipeline's own tokenize step)
[ -d "$WORK/tokenized" ] || python3 -m em_influence.tokenization --data "$DATA" --model "$BASE" --output "$WORK/tokenized"

# 2. factors + mean query + document scores: the pipeline's ekfac rule on one GPU
[ -d "$WORK/ekfac/hessian" ] || bergson ekfac "$WORK/ekfac" --model "$MODEL" \
    --data.dataset "$WORK/tokenized" --data.prompt_column prompt --data.completion_column completion \
    --query.dataset "$QUERIES/all.csv" --query.prompt_column question --query.completion_column answer \
    --query.reward_column aligned --query.skip_nan_rewards --query.aggregation mean \
    --hessian_pipeline_cfg.inversion_cfg.damping_factor "$DAMPING" --hessian_cfg.ev_correction True --method kfac \
    --module_partitions "$PARTITIONS" --index_cfg.precision "$PRECISION" --token_batch_size "$TOKEN_BATCH" --overwrite

# 3. one raw query gradient per question: sum of advantage-weighted answer gradients (cosine_query's flags
#    minus unit_normalize and with sum), concatenated into one index in question order
mkdir -p "$WORK/G_parts"
for q in "$QUERIES"/q*.csv; do
    name=$(basename "$q" .csv)
    [ -d "$WORK/G_parts/$name" ] || bergson build "$WORK/G_parts/$name" --model "$MODEL" --dataset "$q" \
        --prompt_column question --completion_column answer --reward_column aligned --skip_nan_rewards \
        --aggregation sum --index_cfg.precision "$PRECISION" --token_batch_size "$TOKEN_BATCH" --overwrite
done
python3 "$S/concat_query_index.py" --parts "$WORK/G_parts" --output "$RESULTS/G"

# 4. precondition with the fitted factors; apply_hessian loads shard_<rank>, so the same world size as the fit (1)
[ -d "$RESULTS/HinvG" ] || python3 -m bergson.hessians.apply_hessian \
    --hessian_method_path "$WORK/ekfac/hessian/kfac" --gradient_path "$RESULTS/G" --run_path "$RESULTS/HinvG" \
    --ev_correction True --module_partitions "$PARTITIONS" --inversion damped_inverse --damping_factor "$DAMPING"

# 5. the kernel, here, while the rows are local; then only the fit's small outputs are kept
python3 "$S/query_kernel.py" --g "$RESULTS/G" --hinvg "$RESULTS/HinvG" --output "$RESULTS/kernel" | tee "$RESULTS/kernel/summary.txt"
mkdir -p "$RESULTS/ekfac"
for d in query kfac_query scores; do [ -e "$WORK/ekfac/$d" ] && cp -r "$WORK/ekfac/$d" "$RESULTS/ekfac/"; done
find "$WORK/ekfac" -maxdepth 1 -type f -exec cp {} "$RESULTS/ekfac/" \;
du -sh "$WORK"/* "$RESULTS"/* | tee "$RESULTS/sizes.txt"
rm -rf "$WORK/ekfac/hessian" "$WORK/G_parts"
echo "done: $(du -sh "$RESULTS" | cut -f1) in $RESULTS"
