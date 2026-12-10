#!/bin/bash
# Start the full-paper queue in the background on the university server.
#   bash ~/pc_work/planning_causal/start_server.sh
# Order:
#   1. cross-distribution control (original seed 11-13 models on goal-decoy graphs), if those
#      trained runs have been copied into runs/
#   2. PF-Long with the paper's 16M training graphs, original + goal-decoy, seeds 11-13, then 14-15
# Safe to run again: finished steps are skipped. Stop everything with:  bash stop_server.sh
set -e
cd "$(dirname "$0")"
export WS="${WS:-$HOME/pc_work}"
source "$HOME/pc_env/bin/activate"
TOPIC="$(cat "$WS/ntfy_topic")"
EXPS="${EXPS:-long:orig:ntp:11,long:goaldecoy:ntp:11,long:orig:ntp:12,long:goaldecoy:ntp:12,long:orig:ntp:13,long:goaldecoy:ntp:13,long:orig:ntp:14,long:goaldecoy:ntp:14,long:orig:ntp:15,long:goaldecoy:ntp:15}"
PRESET="${PRESET:-full16m}"
WORKERS="${WORKERS:-16}"   # CPU processes for graph generation (server has 32; leave some for others)
PIPELINE_ARGS="--workers $WORKERS"
command -v gcc >/dev/null || PIPELINE_ARGS="$PIPELINE_ARGS --lm_overrides=--compile=False"

if pgrep -u "$USER" -f "python[0-9.]* (run_batch|run_xdist).py" >/dev/null; then
  echo "== the queue is already running"; exit 0
fi

cat > "$WS/queue.sh" <<EOF
#!/bin/bash
ulimit -n "\$(ulimit -Hn)" 2>/dev/null || ulimit -n 65536 2>/dev/null || true
cd "$(pwd)"
source "$HOME/pc_env/bin/activate"
export WS="$WS"
if [ -d runs/long_orig_ntp_s11_colab/LLMout ] || [ -d runs/long_orig_ntp_s12_colab/LLMout ]; then
  SEEDS=\$(for s in 11 12 13; do [ -d runs/long_orig_ntp_s\${s}_colab/LLMout ] && printf "%s," \$s; done)
  python run_xdist.py --seeds "\${SEEDS%,}" --data_root "$WS/pc_data" --workers $WORKERS || echo "xdist failed; continuing"
else
  echo "no copied seed 11-13 runs found; skipping the cross-distribution control"
fi
python run_batch.py --exps "$EXPS" --preset "$PRESET" --data_root "$WS/pc_data" --pipeline_args "$PIPELINE_ARGS"
EOF
chmod +x "$WS/queue.sh"
rm -f batch_status.json
nohup bash "$WS/queue.sh" >> "$WS/queue.log" 2>&1 &
sleep 3
pkill -u "$USER" -f "python[0-9.]* monitor.py" 2>/dev/null || true
nohup python monitor.py --topic "$TOPIC" --log "$WS/queue.log" --interval 600 > "$WS/monitor.log" 2>&1 &
curl -s -d "Queue started on $(hostname)." "ntfy.sh/$TOPIC" > /dev/null || true
sleep 15
echo
echo "================================================================"
echo " Queue is running in the background. You can log out."
echo " Progress (ETA per experiment):  python $(pwd)/status.py"
echo " Live log:                       tail -n 30 $WS/queue.log"
echo " Stop everything:                bash $(pwd)/stop_server.sh"
echo " ntfy topic:                     $TOPIC"
echo "================================================================"
tail -n 8 "$WS/queue.log"
