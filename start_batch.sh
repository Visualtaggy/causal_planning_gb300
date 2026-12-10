#!/bin/bash
# One-command launcher for a batch of experiments on a GPU pod.
#
#   bash start_batch.sh                      # default: preprint batch (PF-Long, seeds 12-13, both variants)
#   EXPS="long:goaldecoy:mtp:11" bash start_batch.sh
#
# Installs dependencies, starts the batch in the background, starts the phone monitor,
# and prints your ntfy topic. Safe to run again: finished experiments are skipped.
set -e
cd "$(dirname "$0")"
REPO="$(pwd)"
DATA_ROOT="${DATA_ROOT:-/workspace/pc_data}"
LOG="${LOG:-/workspace/batch.log}"
EXPS="${EXPS:-long:goaldecoy:ntp:12,long:orig:ntp:12,long:goaldecoy:ntp:13,long:orig:ntp:13}"
PRESET="${PRESET:-colab}"
PIPELINE_ARGS="${PIPELINE_ARGS:-}"

echo "== installing dependencies"
pip install -q tqdm matplotlib networkx scipy pyyaml transformers wandb tiktoken datasets orjson h5py

TOPIC_FILE=/workspace/ntfy_topic
mkdir -p /workspace
if [ ! -s "$TOPIC_FILE" ]; then
  echo "pc-$(head -c6 /dev/urandom | od -An -tx1 | tr -d ' \n')" > "$TOPIC_FILE"
fi
TOPIC="$(cat "$TOPIC_FILE")"

if pgrep -f "python[0-9.]* run_batch.py" >/dev/null; then
  echo "== a batch is already running; not starting another"
else
  echo "== starting batch: $EXPS"
  nohup python run_batch.py --exps "$EXPS" --preset "$PRESET" --data_root "$DATA_ROOT" --pipeline_args "$PIPELINE_ARGS" >> "$LOG" 2>&1 &
fi
sleep 5
pkill -f "python[0-9.]* monitor.py" 2>/dev/null || true
nohup python monitor.py --topic "$TOPIC" --log "$LOG" > /workspace/monitor.log 2>&1 &
curl -s -d "Batch started on the pod. Monitor is on." "ntfy.sh/$TOPIC" > /dev/null || true

echo
echo "================================================================"
echo " Batch is running in the background. You can close the browser."
echo " ntfy topic (subscribe in the app):  $TOPIC"
echo " Check progress any time:            python $REPO/status.py"
echo " Full log:                           tail -n 30 $LOG"
echo "================================================================"
