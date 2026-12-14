#!/usr/bin/env bash
# Laptop side: rent a Vast.ai box that runs a judge script hands-off (clone, setup, judge, upload, self-destroy).
# Secrets come from ~/.config/em_influence/vast.env (export HF_TOKEN=..., export VAST_API_KEY=...), never from git.
# If the clone fails the box destroys itself at once; everything after that runs under vast_job.sh's watchdog.
#   bash vast_rent.sh <offer id> <judge script name in em_influence/scripts> [judge args...]
#   e.g. bash vast_rent.sh 59875897 vast_judge_test.sh --overwrite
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
onstart="cd /workspace && (git clone -q --branch $BRANCH --single-branch https://github.com/tomingebretsencarlson/em_influence.git \
|| { curl -s -X DELETE https://console.vast.ai/api/v0/instances/\${VAST_CONTAINERLABEL#C.}/ -H \"Authorization: Bearer \$VAST_API_KEY\"; exit 1; }) \
&& bash $S/vast_job.sh bash -c 'bash $S/vast_setup.sh && $judge'"
echo "onstart: $onstart"
"$VASTAI" create instance "$offer" --image "$IMAGE" --disk "$DISK" --ssh --direct --label judge \
    --env "-e HF_TOKEN=$HF_TOKEN -e VAST_API_KEY=$VAST_API_KEY" --onstart-cmd "$onstart"
