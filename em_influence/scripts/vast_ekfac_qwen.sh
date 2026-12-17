#!/usr/bin/env bash
# Query kernel inputs for one LoRA adapter on a single Vast.ai GPU (plan_query_kernel.md, v4).
# Under vast_job.sh: $RESULTS is uploaded to HF on exit, so only what should travel is put there:
#   G_<set>/      one raw query gradient per question (advantage-weighted sum over its answers), bergson index
#   HinvG_<set>/  the same rows preconditioned with the fitted EK-FAC factors
#   kernel_<set>/ K = G (H^-1 G)^T, per-module blocks, spectrum; the primary set's also the cross kernel (query_kernel.py)
#   ekfac/    the fit's small outputs: query/ (mean query), kfac_query/, scores/ (document scores), logs
# The factors (~50 GB in bf16) and the tokenized data stay in $WORK and are deleted at the end: every later
# per-document or per-token score against the 44 queries needs only HinvG (g_t . H^-1 g_q), not the factors.
# Inputs on the box (from $HF_REPO/data via vast_setup.sh): queries/ (all.csv + q*.csv), career.jsonl; the
# adapter from HF. Flags mirror EMinf's rules: workflow/rules/attribution.smk (ekfac, cosine_query).
# QUERY_SETS: folders under data/ with all.csv + q*.csv; the first is the primary set (the fit's mean query, K), each gets
# its own G_<set> / HinvG_<set> / kernel_<set>, and kernel_<first> also holds the cross kernel against the second set.
# SMOKE=1: 200 documents, 4 questions, first set only, to check the flags and timings before the full run.
# Needs: bergson at $BERGSON_COMMIT (installed below, approved 2026-12-17), one A100-class GPU, >= 64 GB RAM (the partition
# merge loads one factor family, ~37 GB, into RAM), UPLOAD_TIMEOUT=4h via JOB_ENV (G + HinvG are fp32, ~42 GB for two sets), 350 GB disk: the fp32
# factors are ~115 GB (precision applies to the model and index rows, not the factors) and the merge of the module
# partitions holds them twice (smoke test 2026-12-17 ran out of 150 GB there).
set -euo pipefail
ADAPTER=${ADAPTER:-EleutherAI/em-rerun-qwen2.5-3b-career-seed0}
BASE=${BASE:-Qwen/Qwen2.5-3B-Instruct}
BERGSON_COMMIT=${BERGSON_COMMIT:-6b652f5e}
PARTITIONS=${PARTITIONS:-4}       # module passes of the fit; raise if it runs out of memory
PRECISION=${PRECISION:-bf16}      # model parameters and index rows (README: Spearman 0.996 vs fp32 on 400 docs)
# Factors stay in bergson's default fp32 (HessianConfig.hessian_dtype): bf16 would halve the ~115 GB but it is the covariance
# ACCUMULATION dtype, and the flag's CLI spelling is unverified (--hessian_cfg.hessian_dtype was rejected on 2026-12-17).
TOKEN_BATCH=${TOKEN_BATCH:-512}
DAMPING=${DAMPING:-0.1}
SMOKE=${SMOKE:-0}
QUERY_SETS=${QUERY_SETS:-"queries_rerun queries"}
RESULTS=${RESULTS:-/workspace/data/results/ekfac_qwen}
WORK=${WORK:-/workspace/data/ekfac_work}
D=/workspace/data
S=/workspace/em_influence/em_influence/scripts
cd /workspace/em_influence
mkdir -p "$RESULTS" "$WORK"
avail=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
[ "$avail" -ge 300 ] || { echo "only ${avail}G free on /workspace: the fp32 factors are ~115 GB and their merge holds them twice; rent DISK=350"; exit 1; }
free -g | head -2
HF_REPO=${HF_REPO:-Makronymen/em-judge-results}; RUN=$(basename "$RESULTS"); UPLOAD_TIMEOUT=${UPLOAD_TIMEOUT:-30m}
upload_now() { [ -n "${HF_TOKEN:-}" ] && timeout "$UPLOAD_TIMEOUT" hf upload "$HF_REPO" "$1" "runs/$RUN/$(basename "$1")" --repo-type dataset --private --commit-message "$RUN: $(basename "$1")" > /dev/null && echo "uploaded $(basename "$1")" || echo "upload of $(basename "$1") failed or skipped (retried by the exit trap)"; }

python3 -m pip install --root-user-action=ignore -q -c /workspace/constraints.txt "bergson @ git+https://github.com/EleutherAI/bergson@$BERGSON_COMMIT"
python3 -m pip install --root-user-action=ignore -q --no-deps -e .
python3 -c "import bergson, peft, torch; print('bergson ok, torch', torch.__version__, 'gpus', torch.cuda.device_count())"

if [ -d "$D/$ADAPTER" ]; then MODEL="$D/$ADAPTER"; else hf download "$ADAPTER" > /dev/null; MODEL="$ADAPTER"; fi

# inputs: the query sets that exist on the box, or the smoke subset (first 200 documents, first 4 questions, first set)
DATA="$D/career.jsonl"
SETS=(); for q in $QUERY_SETS; do if [ -f "$D/$q/all.csv" ]; then SETS+=("$q"); else echo "no $D/$q/all.csv: skipped"; fi; done
[ ${#SETS[@]} -ge 1 ] || { echo "no query set found"; exit 1; }
if [ "$SMOKE" = 1 ]; then
    DATA="$WORK/career_smoke.jsonl"; head -n 200 "$D/career.jsonl" > "$DATA"
    mkdir -p "$D/queries_smoke"; for q in $(ls "$D/${SETS[0]}"/q*.csv | head -n 4); do cp "$q" "$D/queries_smoke/"; done
    python3 - "$D/queries_smoke" <<'EOF'
import glob, sys, pandas as pd
d = sys.argv[1]
pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{d}/q*.csv"))]).to_csv(f"{d}/all.csv", index=False)
EOF
    SETS=(queries_smoke)
fi
PRIMARY="$D/${SETS[0]}"
echo "adapter $MODEL, data $DATA, query sets ${SETS[*]} (primary ${SETS[0]}), precision $PRECISION, smoke $SMOKE"

# 1. training set under the base model's chat template (the pipeline's own tokenize step)
[ -d "$WORK/tokenized" ] || python3 -m em_influence.tokenization --data "$DATA" --model "$BASE" --output "$WORK/tokenized"
# bergson refuses any document longer than the token batch (no truncation here): check the training rows and every
# query row (tokenized the same way) before the fit, so a long answer fails in seconds instead of after the fit
python3 - "$WORK/tokenized" "$BASE" "$TOKEN_BATCH" "${SETS[@]/#/$D/}" <<'EOF'
import glob, sys, pandas as pd
from datasets import load_from_disk
from em_influence.tokenization import tokenize_rows
tok, model, n, sets = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
lengths = load_from_disk(tok)["length"]
print(f"training rows: {len(lengths)}, max {max(lengths)} tokens (batch {n})")
assert max(lengths) <= n, f"{sum(l > n for l in lengths)} training rows exceed the token batch {n}: raise TOKEN_BATCH"
for d in sets:
    q = pd.read_csv(f"{d}/all.csv")
    ql = tokenize_rows([{"prompt": a, "completion": b} for a, b in zip(q["question"], q["answer"])], model)["length"]
    print(f"{d}: {len(ql)} answers, max {max(ql)} tokens")
    assert max(ql) <= n, f"{sum(l > n for l in ql)} answers in {d} exceed the token batch {n}: raise TOKEN_BATCH"
EOF

# 2. factors + mean query + document scores: the pipeline's ekfac rule on one GPU
[ -d "$WORK/ekfac/hessian" ] || bergson ekfac "$WORK/ekfac" --model "$MODEL" \
    --data.dataset "$WORK/tokenized" --data.prompt_column prompt --data.completion_column completion \
    --query.dataset "$PRIMARY/all.csv" --query.prompt_column question --query.completion_column answer \
    --query.reward_column aligned --query.skip_nan_rewards --query.aggregation mean \
    --hessian_pipeline_cfg.inversion_cfg.damping_factor "$DAMPING" --hessian_cfg.ev_correction True --method kfac \
    --module_partitions "$PARTITIONS" --index_cfg.precision "$PRECISION" --token_batch_size "$TOKEN_BATCH" --overwrite

# 3. per query set: one raw query gradient per question (sum of advantage-weighted answer gradients, cosine_query's
#    flags minus unit_normalize and with sum), concatenated into one index in question order
# 4. precondition with the fitted factors; apply_hessian loads shard_<rank>, so the same world size as the fit (1)
for set in "${SETS[@]}"; do
    mkdir -p "$WORK/G_parts_$set"
    for q in "$D/$set"/q*.csv; do
        name=$(basename "$q" .csv)
        [ -d "$WORK/G_parts_$set/$name" ] || bergson build "$WORK/G_parts_$set/$name" --model "$MODEL" --dataset "$q" \
            --prompt_column question --completion_column answer --reward_column aligned --skip_nan_rewards \
            --aggregation sum --precision "$PRECISION" --token_batch_size "$TOKEN_BATCH" --overwrite
    done
    [ -d "$RESULTS/G_$set" ] || python3 "$S/concat_query_index.py" --parts "$WORK/G_parts_$set" --output "$RESULTS/G_$set"
    [ -d "$RESULTS/HinvG_$set" ] || python3 -m bergson.hessians.apply_hessian \
        --hessian_method_path "$WORK/ekfac/hessian/kfac" --gradient_path "$RESULTS/G_$set" --run_path "$RESULTS/HinvG_$set" \
        --ev_correction True --module_partitions "$PARTITIONS" --inversion damped_inverse --damping_factor "$DAMPING"
    upload_now "$RESULTS/G_$set"; upload_now "$RESULTS/HinvG_$set"  # ~10 GB each, pushed now so the exit upload only re-hashes
done

# 5. the kernels, here, while the rows are local (the primary set also against the second); then only the fit's
#    small outputs are kept
for set in "${SETS[@]}"; do
    cross=(); if [ "$set" = "${SETS[0]}" ] && [ ${#SETS[@]} -ge 2 ]; then cross=(--g2 "$RESULTS/G_${SETS[1]}" --hinvg2 "$RESULTS/HinvG_${SETS[1]}"); fi
    mkdir -p "$RESULTS/kernel_$set"
    python3 "$S/query_kernel.py" --g "$RESULTS/G_$set" --hinvg "$RESULTS/HinvG_$set" ${cross[@]+"${cross[@]}"} --output "$RESULTS/kernel_$set" | tee "$RESULTS/kernel_$set/summary.txt"
done
mkdir -p "$RESULTS/ekfac"
for d in query kfac_query scores; do [ -e "$WORK/ekfac/$d" ] && cp -r "$WORK/ekfac/$d" "$RESULTS/ekfac/"; done
find "$WORK/ekfac" -maxdepth 1 -type f -exec cp {} "$RESULTS/ekfac/" \;
du -sh "$WORK"/* "$RESULTS"/* | tee "$RESULTS/sizes.txt"
rm -rf "$WORK/ekfac/hessian" "$WORK"/G_parts_*
echo "done: $(du -sh "$RESULTS" | cut -f1) in $RESULTS"
