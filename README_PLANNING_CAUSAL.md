# planning_causal — is "branch awareness" just goal-connectedness?

Built on the authors' release of *Internal Planning in Language Models: Characterizing Horizon and
Branch Awareness* (Ustaomeroglu et al., ICLR 2026). Their scripts are used as-is wherever possible;
every change is listed below and marked `[planning_causal]` in the code.

## The experiment

The paper's branch ratio compares MI(prefix; alternative correct path) with MI(prefix; decoy).
Their decoys hang off the **start** and never reach the goal, and the generator never branches off
the goal, so the goal's only neighbours are the two correct paths. A model that backward-chains from
the goal (Brinkmann et al., ACL 2024) would represent both correct paths for free, so a ratio > 1 is
predicted without any "keeping alternatives alive".

We add **goal-side decoys**: same-length chains attached to the goal, unreachable from the start.
One trained model then gives a 2×2:

| path | start-connected | goal-connected |
|---|---|---|
| alt (unchosen correct path) | yes | yes |
| start decoy (paper's control) | yes | no |
| goal decoy (new control) | no | yes |

- `alt ≈ goal decoy` and `goal decoy > start decoy` → the paper's ratio reflects goal-connectedness.
- `alt > goal decoy` → genuine evidence of branch awareness.

A planted-signal test (`tests/test_analysis.py`) shows a model that only encodes goal-connected
nodes yields a paper-style ratio of ~7 (paper: 7.6 on PF-Short).

## Run a batch on a GPU pod (recommended)

```
cd /workspace && unzip -q -o planning_causal.zip && bash planning_causal/start_batch.sh
```

Default batch = the preprint set: PF-Long, both variants, seeds 12 and 13 (NTP). Other sets:
`EXPS="long:goaldecoy:mtp:11,long:orig:mtp:11" bash planning_causal/start_batch.sh`.
It installs dependencies, runs the experiments one after another in the background, and starts a
phone monitor (ntfy) that reports each finished experiment, a crash, and the end of the batch.
Progress and ETA: `python planning_causal/status.py`.

MI now uses 500k samples by default in the `colab` preset (seed-11 runs used 1M); debiased MI is
comparable, the null is about twice as large, and CIs are about 1.4x wider.

The analysis also reports two clutter baselines (nodes on no path): `clutter_rand` (random) and
`clutter_neargoal` (2 hops from the goal), each compared with every path position on the same samples.

## Run it

Colab: open `planning_causal_colab.ipynb` and run the cells in order (A100 runtime).

Anywhere else, one command per experiment, run from this folder:

```
python run_pipeline.py --task long --variant goaldecoy --objective ntp --seed 11 --preset colab
```

| flag | values |
|---|---|
| `--task` | `short` (PF-Short) / `long` (PF-Long) |
| `--variant` | `orig` (paper data) / `goaldecoy` (adds goal-side decoys) |
| `--objective` | `ntp` / `mtp` (paper's shared-heads MTL) |
| `--preset` | `smoke` (tiny, minutes) / `colab` (paper model; 4M train samples) / `paper` (16M samples) |
| `--stages` | subset of `configs,data,lm,vq,mi,analyze` |
| `--force` | redo stages, e.g. `--force mi` |
| `--data_root` | where datasets go (use local disk on Colab) |

Re-running the same command skips finished stages and resumes LM training from its checkpoint.
Results: `runs/<exp>/branch_results.json`. The headline numbers are the debiased MI differences
(bits) with paired 95% CIs. Debiased ratios are shown only when the denominator is above its null.

## Outputs per experiment (`runs/<exp>/`)

- `LLMout/` LM checkpoint + `final_accuracy_results.txt`
- `vqvae*_out/` VQ-VAE checkpoints
- `mi_out/` authors' MI outputs (unchanged) + `codes.npz` (per-sample codes)
- `branch_results.json` our analysis
- `pipeline.log` full log

## Changes to the authors' code

Added (missing from their release; reconstructed):
- `configurator.py` (standard nanoGPT configurator, imported by the trainer).
- `path_finding_llm_evaluation.py` (`evaluate_path_accuracy`: greedy decode; correct iff it exactly
  matches any correct path). Verified with oracle models in `tests/test_eval.py`.

Modified:
- `data/path_finding/path_finding_generate_multi_cpu.py`
  - `n_goal_decoy` option (default 0 = original behaviour).
  - Poisson branching now uses a per-graph seeded NumPy RNG. The original used the unseeded global
    `np.random`, which is irreproducible and duplicated across forked workers. The distribution is
    unchanged; set `"legacy_global_np_rng": true` to restore the old behaviour.
- `path_finding_llm_utilities.py`: dataset also returns goal-decoy paths (empty for paper data).

New files (the originals are untouched):
- `mi_calc_full_path_ext.py`, `mi_calc_full_path_long2_61_ext.py`: copies of the authors' MI scripts
  that also encode all start/goal decoys and dump per-sample codes. Their StreamingInfo outputs
  are unchanged, and our MI matches theirs exactly.
- `branch_analysis.py`: plug-in MI (the same estimator as the paper), shuffle null, debiased MI,
  paired half-sample CIs.
- `make_configs.py`: generates every config from the authors' templates; `run_pipeline.py` is the driver.

## Things found in the original code worth noting in the paper

1. PF-Long models were trained for only 2000 of the 9537 iterations their LR schedule was set for
   (`max_iters = 2000`, while warmup/decay use the full schedule). The reported NTP/MTP accuracies
   (0.60 / 0.85) are therefore from models stopped near peak LR. We reproduce this exactly; use
   `--full_schedule --max_iters N` for converged models.
2. The training loss is computed without an attention mask (left pads are attended), while
   generation and evaluation mask the pads. We keep this for fidelity.
3. The path VQ-VAE is trained on uniformly random node-id sequences: it is a generic label
   compressor, not a task-trained model.
4. MI uses a plug-in estimator with no null. With K_prefix × K_path = 256 × 512 cells, the bias is
   not negligible unless N is in the millions; `branch_analysis.py` reports the shuffle null.

## Tests

```
python tests/test_eval.py . runs/<data_dir>/samples/val.jsonl <max_nodes>   # evaluator vs oracle models
python tests/test_analysis.py .                                            # planted-signal analysis test
```

## Cross-distribution control (original models on goal-decoy graphs)

Reuses the trained original-data runs (LM + VQ-VAE, no retraining) and measures MI on goal-decoy
graphs built within the original 28-label budget:

```
bash planning_causal/start_xdist.sh            # all of seeds 11,12,13
SEEDS=12,13 bash planning_causal/start_xdist.sh
```

Needs `runs/long_orig_ntp_s<seed>_colab/LLMout` and `vqvae61_out` from the earlier runs. Results:
`runs/long_orig_ntp_s<seed>_colab/branch_results_xdist.json`. About 1.5 h per seed on an A100.

## University GPU server (no admin rights)

```
mkdir -p ~/pc_work && python3 -m zipfile -e ~/planning_causal_server.zip ~/pc_work/
bash ~/pc_work/planning_causal/server_setup.sh     # once: Python env in ~/pc_env
bash ~/pc_work/planning_causal/start_server.sh     # queue: cross-distribution control, then full16m runs
python ~/pc_work/planning_causal/status.py          # progress
bash ~/pc_work/planning_causal/stop_server.sh       # stop (resume with start_server.sh)
```
Everything lives in ~/pc_work (override with WS=...). Preset `full16m` = colab with 16M training graphs.

## Full-paper experiments (phase 1: no LM retraining)

`bash start_phase1.sh` on the server runs, in order, with ntfy notifications:

1. `causal_tests.py --run runs/<exp>`: linear probes per layer (0 = embeddings) at ':' / start / t1;
   edge interventions that keep token positions fixed (cut the alternative path in the middle, at the
   goal, at the start; cut the start decoy; cut the goal decoy); behaviour under each; activation
   patching of the edited edge one layer at a time. Output `causal_results.json`, `causal_summary.txt`.
   Checks: `python tests/test_causal.py <run> <jsonl>`.
2. `run_layers.py --sources emb`: the paper's VQ-VAE + MI with H built from token embeddings only.
   `--sources b1`: from the first block only. Output `branch_results_emb.json` / `_b1.json`.
   (`layer_source` key in the VQ-VAE config; default unchanged.)
3. `run_xdist.py --preset full16m --seeds 11,12,13,14`: paper-scale original models on goal-decoy graphs.

Phase 2 (needs LM training): PF-Short and MTP via `run_batch.py`, e.g.
`EXPS="short:orig:ntp:11,short:goaldecoy:ntp:11" PRESET=full16m bash start_batch.sh`.
