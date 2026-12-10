#!/bin/bash
# Installs the few extra Python packages phase 1 needs, WITHOUT touching the container's PyTorch.
# Use inside a GPU container that already has a working PyTorch for this GPU (e.g. the image used for
# other training on the same cluster, or an NVIDIA NGC PyTorch image recent enough for the GPU).
set -e
cd "$(dirname "$0")"
python -c "import torch; assert torch.cuda.is_available(), 'no GPU visible'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
need=""
for m in numpy scipy tqdm matplotlib networkx h5py orjson yaml transformers tiktoken; do
  python -c "import $m" 2>/dev/null || need="$need $m"
done
need="${need/yaml/pyyaml}"
if [ -n "$need" ]; then
  echo "== installing:$need"
  pip freeze 2>/dev/null | grep -iE '^(torch|numpy|triton)==' > /tmp/pc_pins.txt || true
  pip install -q $need -c /tmp/pc_pins.txt
fi
python run_gb300.py --check
