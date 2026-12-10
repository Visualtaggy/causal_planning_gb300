#!/bin/bash
# Stop the queue and everything it started (only your own processes). Finished steps are kept;
# start_server.sh resumes where it stopped.
pkill -u "$USER" -f "(queue|phase1).sh" 2>/dev/null
pkill -u "$USER" -f "python[0-9.]* (run_batch|run_xdist|run_layers|causal_tests|run_pipeline|monitor|path_finding_|mi_calc_|branch_analysis).*" 2>/dev/null
sleep 2
echo "Stopped. GPU now:"; nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
