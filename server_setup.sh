#!/bin/bash
# One-time setup on a university GPU server (no admin rights needed).
#   bash ~/pc_work/planning_causal/server_setup.sh
# Creates a private Python environment in ~/pc_env with PyTorch and the pipeline's packages.
set -e
WS="${WS:-$HOME/pc_work}"
mkdir -p "$WS/pc_data" "$WS/planning_causal/runs"

if [ ! -x "$HOME/pc_env/bin/python" ]; then
  if ! command -v uv >/dev/null && [ ! -x "$HOME/.local/bin/uv" ]; then
    echo "== installing uv (Python package manager, into ~/.local/bin)"
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
  echo "== creating Python environment ~/pc_env"
  "$UV" venv --seed --python 3.12 "$HOME/pc_env"
fi
source "$HOME/pc_env/bin/activate"
echo "== installing PyTorch and packages (a few minutes the first time)"
pip install -q --upgrade pip
pip install -q torch numpy tqdm matplotlib networkx scipy pyyaml transformers wandb tiktoken datasets orjson h5py

# phone notifications: same ntfy topic as before unless NTFY_TOPIC is given
TOPIC="${NTFY_TOPIC:-$(cat "$WS/ntfy_topic" 2>/dev/null || echo pc-d1199299509d)}"
echo "$TOPIC" > "$WS/ntfy_topic"

echo
echo "== checks"
python - <<'PY'
import torch
print("PyTorch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
PY
if command -v gcc >/dev/null; then echo "C compiler: found (fast compiled training enabled)"; \
else echo "C compiler: NOT found (training will run uncompiled, somewhat slower)"; fi
echo "Disk free in your home folder:"; df -h "$HOME" | tail -1
quota -s 2>/dev/null | tail -2 || true
echo "ntfy topic: $TOPIC"
echo
echo "Setup finished."
