#!/usr/bin/env python3
"""
[planning_causal] Does the branch-awareness signal need any computation?

Re-runs the paper's VQ-VAE + MI measurement on an existing trained run, but builds the prefix
representation H from a different set of layers (see layer_select.py):
    emb     token embeddings only (no attention, no MLP)
    b1      the output of the first transformer block only (one attention hop)
The LM is not retrained. Results are directly comparable with branch_results.json of the same run.

    python run_layers.py --seeds 11,12,13 --variant orig --sources emb,b1

Writes per run (runs/long_<variant>_ntp_s<seed>_<preset>/):
    vqvae61_<src>_out/   mi_out_<src>/   branch_results_<src>.json
Finished steps are skipped, so re-running resumes.
"""
import os, argparse, json, pathlib, sys, time

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_pipeline import sh, usable_cpus  # noqa: E402
from run_xdist import notify, WS  # noqa: E402

SOURCES = {"emb": "emb", "b1": [0], "paper": None}  # paper = the authors' own layer choice (re-trained VQ-VAE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="11,12,13")
    ap.add_argument("--variant", default="orig", choices=["orig", "goaldecoy"])
    ap.add_argument("--preset", default="full16m")
    ap.add_argument("--sources", default="emb,b1")
    ap.add_argument("--vq_iters", type=int, default=60000, help="as in the paper's VQ-VAE config")
    ap.add_argument("--mi_samples", type=int, default=500_000)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--data_root", default=str(WS / "pc_data"))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--data_only", action="store_true", help="only generate the vqvae/mi graphs")
    a = ap.parse_args()
    py = sys.executable
    seeds = [int(s) for s in a.seeds.split(",") if s]
    srcs = [s for s in a.sources.split(",") if s]
    for s in srcs:
        if s not in SOURCES:
            sys.exit(f"unknown source {s}; choose from {list(SOURCES)}")

    runs = {}
    for s in seeds:
        run = ROOT / "runs" / f"long_{a.variant}_ntp_s{s}_{a.preset}"
        if not (run / "LLMout" / "ckpt.pt").exists() or not (run / "configs" / "vqvae61.json").exists():
            sys.exit(f"!! {run} needs LLMout/ckpt.pt and configs/vqvae61.json")
        runs[s] = run
    max_nodes = 40 if a.variant == "goaldecoy" else 28

    # ---- data: the paper's vqvae (seed 61) and mi (seed 64) splits, only as many as needed ----
    vq_bs = json.load(open(runs[seeds[0]] / "configs" / "vqvae61.json")).get("batch_size", 32)
    need = dict(vqvae=a.vq_iters * vq_bs + 10_000, mi=a.mi_samples)
    data_dir = pathlib.Path(a.data_root) / f"data_long_{a.variant}_layers"
    samples = data_dir / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    tmpl = json.load(open(ROOT / "data/path_finding/PF_long1decoy_easier_config.json"))
    base = dict(tmpl, max_nodes=max_nodes, n_goal_decoy=(1 if a.variant == "goaldecoy" else 0),
                output_dir=str(samples), visualize=False)
    for split, seed in (("vqvae", 61), ("mi", 64)):
        cfg = dict(base, dataset_name=split, seed=seed, dataset_size=need[split])
        cp = data_dir / f"{split}_config.json"
        json.dump(cfg, open(cp, "w"), indent=2)
        jl = samples / f"{split}.jsonl"
        have = sum(1 for _ in open(jl, "rb")) if jl.exists() else 0
        if have != need[split]:
            notify(f"layers: generating {need[split]} {split} graphs")
            sh([py, "data/path_finding/path_finding_generate_multi_cpu.py", "--config", cp,
                "--skip-block-analysis", "--no-visualize", "--num-workers", a.workers or usable_cpus()])
    _ct = samples / "config_train.json"  # written atomically: parallel tasks may be reading it
    _txt = json.dumps(dict(base, dataset_name="train"), indent=2)
    if not _ct.exists() or _ct.read_text() != _txt:
        _tmp = _ct.with_suffix(f".tmp{os.getpid()}")
        _tmp.write_text(_txt)
        os.replace(_tmp, _ct)
    if a.data_only:
        return

    n_batches = -(-a.mi_samples // a.batch_size)
    for s, run in runs.items():
        rel = run.relative_to(ROOT)
        for src in srcs:
            tag = src
            log = run / f"layers_{tag}.log"
            vq_out = f"vqvae61_{tag}_out"
            # VQ-VAE config: the run's own, with a different layer source
            c = json.load(open(run / "configs" / "vqvae61.json"))
            ls = SOURCES[src]
            c.update(output_dir=str(rel / vq_out), dataset_dir=str(samples), max_iters=a.vq_iters,
                     language_model_ckpt_folder_path=str(rel / "LLMout"),
                     save_interval=min(c.get("save_interval", 1000), a.vq_iters),
                     lr_decay_iters=min(c.get("lr_decay_iters", 1000), a.vq_iters))
            if ls is None:          # paper: keep the run's own layer subsampling and L
                c.pop("layer_source", None)
            else:
                c.update(layer_source=ls, skip_every_layer=1)
                c["vqvae61_config"]["L"] = 1 if ls == "emb" else len(ls)
            cfgp = run / "configs" / f"vqvae61_{tag}.json"
            json.dump(c, open(cfgp, "w"), indent=2)
            if not (run / f".done_vq_{tag}").exists():
                notify(f"layers {run.name} [{tag}]: VQ-VAE started")
                t = time.time()
                sh([py, "path_finding_vqvae61_train.py", "--config", cfgp.relative_to(ROOT)], log)
                (run / f".done_vq_{tag}").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
                print(f"   {run.name} [{tag}] VQ: {(time.time()-t)/3600:.2f} h", flush=True)
            if not (run / f".done_mi_{tag}").exists():
                notify(f"layers {run.name} [{tag}]: MI started")
                sh([py, "mi_calc_full_path_long2_61_ext.py", "--exp_dir", rel, "--LLM_ckpt_folder_dir", "LLMout",
                    "--vqvae61_ckpt_folder_dir", vq_out, "--dataset_dir", samples, "--output_dir", f"mi_out_{tag}",
                    "--batch_size", a.batch_size, "--sync_interval", 50, "--log_interval", 200,
                    "--plot_interval", 0, "--no_store_samples", "--max_batches", n_batches], log)
                (run / f".done_mi_{tag}").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
            out = run / f"branch_results_{tag}.json"
            if not out.exists():
                sh([py, "branch_analysis.py", run / f"mi_out_{tag}" / "codes.npz", "--out", out], log)
            r = json.load(open(out))
            cm = r.get("correct", {}).get("comparisons", {})
            k = "paper_ratio_alt_over_startdecoy@t4"
            if k in cm:
                notify(f"layers {run.name} [{tag}] DONE: t4 alt-startdecoy {cm[k]['diff_debiased_bits']:+.3f} bits "
                       f"({'sig' if cm[k]['diff_excludes_zero'] else 'n.s.'})")
    notify("layers ALL DONE. Download runs/*/branch_results_emb.json and branch_results_b1.json")


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if e.code not in (0, None):
            notify(f"layers STOPPED: {str(e.code)[:300]}")
        raise
