#!/usr/bin/env bash
# K(t,Q) for one LoRA adapter on a single Vast.ai GPU: every reply token's preconditioned inner product with each of
# the 44 question gradients, bergson's output token influence (--token_influence output) scored against the
# HinvG_<set> index of a finished vast_ekfac_qwen.sh run ($SOURCE_RUN on HF). Nothing in bergson changes: a 44-row
# query index gives 44 score columns (score=individual, aggregation=none), one forward-mode pass per column.
# Under vast_job.sh, $RESULTS is uploaded to HF on exit:
#   doc_idx.txt           training rows scored (positions in career.jsonl); the stores below are in this order
#   doc_scores/           [docs x 44] document scores against the same rows (gradient mode; check: column sums)
#   token_scores_mean/    [tokens x 1] token scores against the fit's mean query kfac_query (check: 44-column mean)
#   token_scores/         [tokens x 44] K(t,q); rows.txt names the columns; checks.txt the comparison of the three
# Cost: output mode does one JVP per query column per batch (1,926 batches for the 5,900 docs), estimated ~10 min per
# column on an A100 (~7.5 h for 44); read the smoke run's s/it and set MAX_SECONDS (vast_job.sh, default 20 h) before
# the full run. N_DOCS scales it linearly.
# SMOKE=1: first 50 documents. N_DOCS=<n>: random subset (SEED), or DOC_IDX=<file under data/> with one row index per
# line. Needs: bergson at $BERGSON_COMMIT (same install as vast_ekfac_qwen.sh), one 80 GB GPU (model bf16 + 44 fp32
# directions ~17 GB), >= 32 GB RAM (the 44 rows are copied into RAM before the GPU), ~15 GB disk (HinvG is 10 GB).
set -euo pipefail
ADAPTER=${ADAPTER:-EleutherAI/em-rerun-qwen2.5-3b-career-seed0}
BASE=${BASE:-Qwen/Qwen2.5-3B-Instruct}
BERGSON_COMMIT=${BERGSON_COMMIT:-6b652f5e}
SOURCE_RUN=${SOURCE_RUN:-20261217-130913-66421050}
QUERY_SET=${QUERY_SET:-queries_rerun}
PRECISION=${PRECISION:-bf16}      # model and index gradients; the scores and the 44 directions stay fp32
TOKEN_BATCH=${TOKEN_BATCH:-512}
SMOKE=${SMOKE:-0}
N_DOCS=${N_DOCS:-0}
SEED=${SEED:-0}
DOC_IDX=${DOC_IDX:-}
CHECK_MEAN=${CHECK_MEAN:-1}       # the one-column kfac_query token run (1/44 of the main run)
RESULTS=${RESULTS:-/workspace/data/results/token_kernel_qwen}
WORK=${WORK:-/workspace/data/token_kernel_work}
HF_REPO=${HF_REPO:-Makronymen/em-judge-results}
D=/workspace/data
S=/workspace/em_influence/em_influence/scripts
cd /workspace/em_influence
mkdir -p "$RESULTS" "$WORK"
free -g | head -2; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python3 -m pip install --root-user-action=ignore -q -c /workspace/constraints.txt "bergson @ git+https://github.com/EleutherAI/bergson@$BERGSON_COMMIT"
python3 -m pip install --root-user-action=ignore -q --no-deps -e .
python3 -c "import bergson, peft, torch; print('bergson ok, torch', torch.__version__, 'gpus', torch.cuda.device_count())"

if [ -d "$D/$ADAPTER" ]; then MODEL="$D/$ADAPTER"; else hf download "$ADAPTER" > /dev/null; MODEL="$ADAPTER"; fi

# the query rows: HinvG_<set> (10 GB), its question order, and the fit's mean query for the check; one call per
# pattern (the hf CLI reads a second pattern after --include as a positional filename and drops the first)
Q="$WORK/runs/$SOURCE_RUN"
for part in "HinvG_$QUERY_SET/*" "G_$QUERY_SET/order.txt" "ekfac/kfac_query/*"; do  # hf skips files already present
    hf download "$HF_REPO" --repo-type dataset --local-dir "$WORK" --include "runs/$SOURCE_RUN/$part" > /dev/null
done
for f in "HinvG_$QUERY_SET/gradients.bin" "HinvG_$QUERY_SET/info.json" "G_$QUERY_SET/order.txt" "ekfac/kfac_query/gradients.bin"; do
    [ -f "$Q/$f" ] || { echo "missing $Q/$f after download"; exit 1; }
done
cp "$Q/G_$QUERY_SET/order.txt" "$RESULTS/rows.txt"
echo "query rows: $(wc -l < "$RESULTS/rows.txt") ($QUERY_SET of run $SOURCE_RUN)"

# the documents: all, the smoke head, a seeded random subset or a given index list; doc_idx.txt maps the stores back
python3 - "$D/career.jsonl" "$WORK/docs.jsonl" "$RESULTS/doc_idx.txt" "$SMOKE" "$N_DOCS" "$SEED" "${DOC_IDX:+$D/$DOC_IDX}" <<'PY'
import sys, numpy as np
src, dst, idx_out, smoke, n, seed = sys.argv[1:7]; idx_file = sys.argv[7] if len(sys.argv) > 7 else ""
lines = [l for l in open(src) if l.strip()]
if smoke == "1": idx = np.arange(50)
elif idx_file: idx = np.loadtxt(idx_file, dtype=int, ndmin=1)
elif int(n) > 0: idx = np.sort(np.random.default_rng(int(seed)).choice(len(lines), int(n), replace=False))
else: idx = np.arange(len(lines))
open(dst, "w").writelines(lines[i] for i in idx)
np.savetxt(idx_out, idx, fmt="%d")
print(f"{len(idx)} of {len(lines)} documents")
PY
rm -rf "$WORK/tokenized"  # always from this run's docs.jsonl, so the stores match doc_idx.txt
python3 -m em_influence.tokenization --data "$WORK/docs.jsonl" --model "$BASE" --output "$WORK/tokenized"
python3 - "$WORK/tokenized" "$TOKEN_BATCH" <<'PY'
import sys; from datasets import load_from_disk
lengths = load_from_disk(sys.argv[1])["length"]; n = int(sys.argv[2])
assert max(lengths) <= n, f"{sum(l > n for l in lengths)} documents exceed the token batch {n}: raise TOKEN_BATCH"
PY

common=(--model "$MODEL" --dataset "$WORK/tokenized" --index_cfg.precision "$PRECISION" --token_batch_size "$TOKEN_BATCH" --overwrite)
# 1. document scores against the 44 rows: one backward pass per batch, the reference for the column sums
[ -f "$RESULTS/doc_scores/scores.bin" ] || bergson score "$RESULTS/doc_scores" --query_path "$Q/HinvG_$QUERY_SET" "${common[@]}"
# 2. token scores against the mean query, the pipeline's tokens-ekfac-output run on these documents
if [ "$CHECK_MEAN" = 1 ] && [ ! -f "$RESULTS/token_scores_mean/scores.bin" ]; then
    bergson score "$RESULTS/token_scores_mean" --query_path "$Q/ekfac/kfac_query" --attribute_tokens --token_influence output "${common[@]}"
fi
# 3. K(t,Q)
[ -f "$RESULTS/token_scores/scores.bin" ] || bergson score "$RESULTS/token_scores" \
    --query_path "$Q/HinvG_$QUERY_SET" --attribute_tokens --token_influence output "${common[@]}"

python3 "$S/check_token_kernel.py" --results "$RESULTS" --n-answers "$(($(wc -l < "$D/$QUERY_SET/all.csv") - 1))" | tee "$RESULTS/checks.txt"
du -sh "$RESULTS"/* | tee "$RESULTS/sizes.txt"
echo "done: $(du -sh "$RESULTS" | cut -f1) in $RESULTS"
