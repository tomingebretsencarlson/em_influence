#!/usr/bin/env bash
# Hands-off judge job on a Vast.ai box: run a judge script, upload its results + this log to the private HF dataset
# repo, destroy the instance. Billing safety, in order of installation: a watchdog that destroys the instance after
# MAX_SECONDS no matter what; a pre-flight upload that fails fast on a bad token/repo; timeouts on the judge and the
# uploads; an exit trap that uploads whatever exists (pass, fail, Ctrl-C) and then destroys with a checked, retried
# DELETE; if that final upload fails the box is left running (watchdog still caps it) so the results can be fetched. Partial chunks are uploaded; RESUME_FROM=<run name> downloads them back so the judge continues.
# KEEP_ON_FAIL=1 (default when a terminal is attached) skips the destroy after a failure, for debugging at the box.
# Env: HF_TOKEN (write, that repo only), VAST_API_KEY (Instances Write only). Instance id: CONTAINER_ID, else
# VAST_CONTAINERLABEL (C.<id>, set by Vast). Never pass secrets as arguments: the argument line goes into the log.
# Usage: bash vast_job.sh <command...>   e.g. bash vast_job.sh bash vast_judge_test.sh --overwrite
#        or, from onstart: bash vast_job.sh bash -c "bash vast_setup.sh && bash vast_judge_full.sh"
set -uo pipefail
export PATH=/usr/local/bin:$PATH
HF_REPO=${HF_REPO:-Makronymen/em-judge-results}
MAX_SECONDS=${MAX_SECONDS:-72000}            # 20 h hard cap on the whole job
UPLOAD_TIMEOUT=${UPLOAD_TIMEOUT:-30m}       # per hf upload call; raise for jobs with tens of GB of results
CONTAINER_ID=${CONTAINER_ID:-${VAST_CONTAINERLABEL:-}}; CONTAINER_ID=${CONTAINER_ID#C.}
API=https://console.vast.ai/api/v0/instances
RUN=${RUN:-$(date -u +%Y%m%d-%H%M%S)-${CONTAINER_ID:-noid}}
export RESULTS=${RESULTS:-/workspace/data/results/$RUN}
LOG=/workspace/data/job-$RUN.log
mkdir -p "$RESULTS"
exec > >(tee -a "$LOG") 2>&1

destroy() {
    for _ in 1 2 3 4 5 6; do
        curl -fsS --retry 3 -X DELETE "$API/$CONTAINER_ID/" -H "Authorization: Bearer $VAST_API_KEY" | grep -q '"success": *true' && { echo "instance $CONTAINER_ID destroyed"; return 0; }
        sleep 60
    done
    echo "DESTROY FAILED for instance $CONTAINER_ID: destroy it by hand"; return 1
}
upload() { timeout "$UPLOAD_TIMEOUT" hf upload "$HF_REPO" "$1" "$2" --repo-type dataset --private --commit-message "$3"; }

# watchdog first: nothing below can leave the box billing past MAX_SECONDS
if [ -n "$CONTAINER_ID" ] && [ -n "${VAST_API_KEY:-}" ]; then
    ( sleep "$MAX_SECONDS"; curl -s --retry 5 -X DELETE "$API/$CONTAINER_ID/" -H "Authorization: Bearer $VAST_API_KEY" ) > /dev/null 2>&1 & disown
fi
[ -t 0 ] && KEEP_ON_FAIL=${KEEP_ON_FAIL:-1}

finish() {
    status=$?
    echo "job exited with status $status at $(date -u +%FT%TZ)"
    sleep 1
    ok=1
    [ -n "$(ls -A "$RESULTS")" ] && { upload "$RESULTS" "runs/$RUN" "judge run $RUN (status $status)" || ok=0; }
    upload "$LOG" "runs/$RUN/job.log" "log $RUN (status $status)" || ok=0
    [ $ok = 1 ] && echo "uploaded to https://huggingface.co/datasets/$HF_REPO/tree/main/runs/$RUN"
    if [ "$status" -ne 0 ] && [ "${KEEP_ON_FAIL:-0}" = 1 ]; then echo "KEEP_ON_FAIL: instance left running"; return; fi
    if [ $ok = 0 ]; then echo "UPLOAD FAILED: instance left running for a manual upload (the watchdog destroys it at MAX_SECONDS)"; return; fi
    destroy
}
trap finish EXIT

[ $# -ge 1 ] || { echo "usage: vast_job.sh <command...>"; exit 2; }
: "${HF_TOKEN:?set HF_TOKEN}" "${VAST_API_KEY:?set VAST_API_KEY}" "${CONTAINER_ID:?instance id not found: set CONTAINER_ID}"
echo "run $RUN: $*  (max ${MAX_SECONDS}s, results $RESULTS)"
upload "$LOG" "runs/$RUN/job.log" "preflight $RUN" > /dev/null || { echo "pre-flight upload to $HF_REPO failed: check HF_TOKEN / repo"; exit 3; }
if [ -n "${RESUME_FROM:-}" ]; then
    hf download "$HF_REPO" --repo-type dataset --include "runs/$RESUME_FROM/*" --local-dir /workspace/prev > /dev/null
    cp -r "/workspace/prev/runs/$RESUME_FROM/." "$RESULTS/"; rm -f "$RESULTS/job.log"
    echo "resuming from runs/$RESUME_FROM: $(find "$RESULTS" -name attributions.csv | wc -l) metric file(s)"
fi
timeout -k 10m "$((MAX_SECONDS - 3600))s" "$@"
