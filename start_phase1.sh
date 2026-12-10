#!/bin/bash
# Phase 1 of the full paper: experiments that reuse the trained paper-scale models (no LM training).
#   bash ~/pc_work/planning_causal/start_phase1.sh
# Order (each step is skipped if already finished, so re-running resumes):
#   1. causal_tests.py    probes + edge interventions + activation patching, original and goal-decoy
#                         models, seeds 11-15 where the run folder exists    (~20-40 min per model)
#   2. run_layers.py emb  paper's VQ-VAE+MI on token embeddings only, original seeds 11-13 (~3-4 h each)
#   3. run_xdist.py       paper-scale original models on goal-decoy graphs, seeds 11-14   (~2 h each)
#   4. run_layers.py b1   same as 2 with the first block's output                          (~3-4 h each)
# Stop with: bash stop_server.sh
set -e
cd "$(dirname "$0")"
export WS="${WS:-$HOME/pc_work}"
[ -f "$HOME/pc_env/bin/activate" ] && source "$HOME/pc_env/bin/activate"
TOPIC="$(cat "$WS/ntfy_topic" 2>/dev/null || true)"
WORKERS="${WORKERS:-16}"
if pgrep -u "$USER" -f "phase1.sh|python[0-9.]* (run_batch|run_xdist|run_layers|causal_tests).py" >/dev/null; then
  echo "== something is already running (see tail $WS/phase1.log, or bash stop_server.sh)"; exit 0
fi
Q="$WS/phase1.sh"
{
  echo '#!/bin/bash'
  echo 'ulimit -n "$(ulimit -Hn)" 2>/dev/null || ulimit -n 65536 2>/dev/null || true'
  echo "cd '$(pwd)'"
  echo "[ -f '$HOME/pc_env/bin/activate' ] && source '$HOME/pc_env/bin/activate'"
  echo "export WS='$WS' PYTHONUNBUFFERED=1"
  echo 'for v in orig goaldecoy; do for s in 11 12 13 14 15; do'
  echo '  r=runs/long_${v}_ntp_s${s}_full16m'
  echo "  [ -f \$r/LLMout/ckpt.pt ] && { python causal_tests.py --run \$r --data_root '$WS/pc_data' --workers $WORKERS || echo \"causal \$r failed\"; }"
  echo 'done; done'
  echo "python run_layers.py --seeds 11,12,13 --variant orig --sources emb --data_root '$WS/pc_data' --workers $WORKERS || echo 'layers emb failed'"
  echo "python run_xdist.py --seeds 11,12,13,14 --preset full16m --data_root '$WS/pc_data' --workers $WORKERS || echo 'xdist failed'"
  echo "python run_layers.py --seeds 11,12,13 --variant orig --sources b1 --data_root '$WS/pc_data' --workers $WORKERS || echo 'layers b1 failed'"
  echo "python -c \"from run_xdist import notify; notify('PHASE 1 ALL DONE')\""
} > "$Q"
chmod +x "$Q"
nohup bash "$Q" >> "$WS/phase1.log" 2>&1 &
if [ -n "$TOPIC" ]; then curl -s -d "Phase 1 started on $(hostname)." "ntfy.sh/$TOPIC" > /dev/null || true; fi
sleep 20
echo
echo "================================================================"
echo " Phase 1 is running in the background. You can log out."
echo " Live log:        tail -n 30 $WS/phase1.log"
echo " Stop everything: bash $(pwd)/stop_server.sh"
echo " ntfy topic:      $TOPIC"
echo "================================================================"
tail -n 8 "$WS/phase1.log"
