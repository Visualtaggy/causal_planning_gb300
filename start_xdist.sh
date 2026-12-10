#!/bin/bash
# Cross-distribution control (original models on goal-decoy graphs). Runs in the background;
# phone notifications go to the same ntfy topic as the main batch.
#   bash planning_causal/start_xdist.sh
set -e
cd "$(dirname "$0")"
pip install -q tqdm matplotlib networkx scipy pyyaml transformers wandb tiktoken datasets orjson h5py
if pgrep -f "python[0-9.]* run_xdist.py" >/dev/null; then
  echo "== already running"; exit 0
fi
nohup python run_xdist.py --seeds "${SEEDS:-11,12,13}" --data_root "${DATA_ROOT:-/workspace/pc_data}" >> /workspace/xdist.log 2>&1 &
sleep 20
echo
echo "================================================================"
echo " Running in the background. You can close the browser."
echo " Progress:  tail -n 20 /workspace/xdist.log"
echo " ntfy topic: $(cat /workspace/ntfy_topic 2>/dev/null || echo '(none found)')"
echo "================================================================"
tail -n 8 /workspace/xdist.log
