#!/usr/bin/env bash
# Laptop side: rent a Vast.ai box that runs a judge script hands-off (clone, setup, judge, upload, self-destroy).
# Secrets come from ~/.config/em_influence/vast.env (export HF_TOKEN=..., export VAST_API_KEY=...), never from git.
# If anything before the job wrapper fails (mkdir, clone) the box destroys itself at once; after that vast_job.sh's
# watchdog and exit trap own the destroy, with one more fallback destroy if the wrapper itself exits abnormally.
#   [METRICS="..."] [JOB_ENV="VAR=.. VAR=.."] [DISK=..] bash vast_rent.sh <offer id> <script name in em_influence/scripts> [args...]
#   e.g. bash vast_rent.sh 59875897 vast_judge_test.sh --overwrite
#        METRICS="limiting_v1 limiting_v2" bash vast_rent.sh 59875897 vast_judge_full.sh
#        JOB_ENV="SKIP_JUDGE=1 SMOKE=1" DISK=150 bash vast_rent.sh 59875897 vast_ekfac_qwen.sh   (JOB_ENV is exported for setup and job)
set -euo pipefail
VASTAI=${VASTAI:-$HOME/.venvs/vast/bin/vastai}
IMAGE=${IMAGE:-vllm/vllm-openai:v0.29.0}
DISK=${DISK:-60}
BRANCH=${BRANCH:-token-attribution-test}
source "${VAST_ENV:-$HOME/.config/em_influence/vast.env}"
: "${HF_TOKEN:?}" "${VAST_API_KEY:?}"
offer=$1; shift
S=/workspace/em_influence/em_influence/scripts
judge="bash $S/$1"; shift; [ $# -gt 0 ] && judge="$judge $*"
[ -n "${METRICS:-}" ] && judge="METRICS=\"$METRICS\" $judge"  # forwarded to the judge script; double quotes, since the onstart wraps the command in single quotes
setup="bash $S/vast_setup.sh"; [ -n "${JOB_ENV:-}" ] && setup="export $JOB_ENV; $setup"  # exported, so setup and the job both see it
# everything before vast_job.sh takes over (mkdir, cd, clone) is guarded by one fallback destroy
destroy="curl -s -X DELETE https://console.vast.ai/api/v0/instances/\${VAST_CONTAINERLABEL#C.}/ -H \"Authorization: Bearer \$VAST_API_KEY\""
onstart="{ mkdir -p /workspace && cd /workspace && git clone -q --branch $BRANCH --single-branch https://github.com/tomingebretsencarlson/em_influence.git; } \
|| { $destroy; exit 1; }; bash $S/vast_job.sh bash -c '$setup && $judge' || $destroy"
echo "onstart: $onstart"
"$VASTAI" create instance "$offer" --image "$IMAGE" --disk "$DISK" --ssh --direct --label judge \
    --env "-e HF_TOKEN=$HF_TOKEN -e VAST_API_KEY=$VAST_API_KEY" --onstart-cmd "$onstart"
