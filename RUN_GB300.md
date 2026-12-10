# Phase 1 on the GB300 cluster (Run:ai)

Two files are needed: `planning_causal_gb300.zip` (code) and `pc_models.tar` (~10 GB, the ten
trained language models). No other checkpoints are needed.

## 1. Workload

- Image: the same PyTorch image already used for training on these GB300s (it must already run
  PyTorch on this GPU). No other requirements; the setup script adds a few small Python packages
  and never reinstalls PyTorch.
- GPUs: 2 or 4. More GPUs = faster (all tasks are independent single-GPU jobs).
- CPU / RAM: 32+ CPUs, 128 GB RAM.
- Persistent volume with 100 GB free, mounted e.g. at `/data`.
- Any workload type works (interactive terminal or training job); it can be stopped and restarted,
  finished work is skipped.

## 2. Commands (inside the workload)

```bash
cd /data                                   # the persistent volume
python -m zipfile -e planning_causal_gb300.zip .
mkdir -p planning_causal/runs && tar xf pc_models.tar -C planning_causal/runs
cd planning_causal
bash gb300_setup.sh                        # installs missing packages, then runs the GPU check
```

The check must end with `== check done` and show `models found (orig): [11, 12, 13, 14, 15]` and the
same for goaldecoy. If it says `torch.compile FAILED`, add `PC_NO_COMPILE=1` in front of the next
command.

Start (interactive terminal):

```bash
nohup python run_gb300.py > run_gb300.log 2>&1 &
```

As a training job, use this as the command instead:
`bash -c "cd /data/planning_causal && bash gb300_setup.sh && python run_gb300.py"`

## 3. Progress / results

```bash
python run_gb300.py --status      # done / running / waiting per task
tail -n 20 run_gb300.log
python run_gb300.py --collect     # -> results_phase1.tar.gz (a few MB): send this back
```

`results_phase1.tar.gz` is also written automatically at the end.

## What runs (28 tasks)

| task | what | time each (A100 estimate) |
|---|---|---|
| data | test graphs, CPU only, once | ~20-40 min |
| causal_* (10) | probes, edge interventions, patching | 15-30 min |
| paper_s* (5) | the authors' VQ-VAE+MI re-run (replication check) | ~4 h |
| xdist_s* (5) | original models on goal-decoy graphs (after paper_s*) | ~2 h |
| emb_s* (5) | VQ-VAE+MI on token embeddings only | ~3 h |
| b1_s* (3) | VQ-VAE+MI on the first block only | ~3 h |

Two tasks share each GPU by default (`--per_gpu 2`); these are small models.
Rough total: ~58 A100 GPU-hours; on 2-4 GB300s expect roughly half a day to a day.

Stop: `pkill -f run_gb300.py; pkill -f "causal_tests|run_layers|run_xdist|path_finding_|mi_calc_"`.
Restarting continues where it stopped (a task that was interrupted restarts from its beginning).
