#!/usr/bin/env python3
"""
Cross-distribution control: models trained on the ORIGINAL PF-Long data, evaluated (no retraining)
on goal-decoy graphs. Answers "the goal-decoy model only encodes goal neighbours because its
training data forced it to".

    python run_xdist.py --seeds 11,12,13            # uses runs/long_orig_ntp_s<seed>_colab

For each seed it reuses that run's LM checkpoint and prefix VQ-VAE unchanged and writes
    runs/long_orig_ntp_s<seed>_colab/mi_out_xdist/codes.npz
    runs/long_orig_ntp_s<seed>_colab/branch_results_xdist.json

Test graphs: the paper's PF-Long recipe plus one goal decoy, with the original 28-label budget
(the original models only know labels 1..28). Graphs that do not fit are resampled; this leaves
the number of distractor branch nodes close to the original data (about 6 per graph).
Finished steps are skipped, so re-running after a disconnect resumes.
"""
import argparse, json, os, pathlib, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_pipeline import sh, usable_cpus  # noqa: E402

WS = pathlib.Path(os.environ.get("WS") or ("/workspace" if os.path.isdir("/workspace") else os.path.expanduser("~/pc_work")))
TOPIC_FILE = WS / "ntfy_topic"


def notify(msg):
    print(f"[notify] {msg}", flush=True)
    topic = os.environ.get("NTFY_TOPIC") or (TOPIC_FILE.read_text().strip() if TOPIC_FILE.exists() else "")
    if not topic or os.environ.get("NTFY_DRYRUN"):
        return
    try:
        urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{topic}", data=msg.encode()), timeout=20)
    except Exception as e:
        print(f"[notify] failed: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="11,12,13")
    ap.add_argument("--preset", default="colab", help="which runs to use: runs/long_orig_ntp_s<seed>_<preset>")
    ap.add_argument("--samples", type=int, default=500_000, help="MI samples (paper-comparable: 500k)")
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--data_root", default=str(WS / "pc_data"))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--vq_dir", default="vqvae61_out", help="VQ-VAE folder inside each run (vqvae61_paper_out = retrained by run_layers.py --sources paper)")
    ap.add_argument("--data_only", action="store_true", help="only generate the test graphs")
    a = ap.parse_args()
    py = sys.executable
    seeds = [int(s) for s in a.seeds.split(",") if s]

    # ---- check the trained runs exist before doing anything ----
    runs = {}
    for s in seeds:
        run = ROOT / "runs" / f"long_orig_ntp_s{s}_{a.preset}"
        llm = list((run / "LLMout").rglob("ckpt.pt")) if (run / "LLMout").exists() else []
        vq = list((run / a.vq_dir).rglob("*.pt")) if (run / a.vq_dir).exists() else []
        if not llm or (not vq and not a.data_only):
            sys.exit(f"!! {run} is missing its LM checkpoint or VQ-VAE (LLMout/ckpt.pt, vqvae61_out/*.pt).\n"
                     f"   These come from the original-data runs; without them this control needs retraining.")
        runs[s] = run
    print("== found trained runs: " + ", ".join(str(r.name) for r in runs.values()), flush=True)

    # ---- test graphs: paper recipe + 1 goal decoy, 28 labels ----
    data_dir = pathlib.Path(a.data_root) / "data_long_goaldecoy28_xdist"
    samples = data_dir / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    tmpl = json.load(open(ROOT / "data/path_finding/PF_long1decoy_easier_config.json"))
    cfg = dict(tmpl, max_nodes=28, n_goal_decoy=1, output_dir=str(samples), visualize=False,
               dataset_name="mi", seed=64, dataset_size=a.samples)
    cfg_path = data_dir / "mi_config.json"
    json.dump(cfg, open(cfg_path, "w"), indent=2)
    jl = samples / "mi.jsonl"
    have = sum(1 for _ in open(jl, "rb")) if jl.exists() else 0
    if have != a.samples:
        notify(f"xdist: generating {a.samples} goal-decoy test graphs")
        sh([py, "data/path_finding/path_finding_generate_multi_cpu.py", "--config", cfg_path,
            "--skip-block-analysis", "--no-visualize", "--num-workers", a.workers or usable_cpus()])
    else:
        print(f"   test graphs present ({have})", flush=True)
    # the MI script reads max_nodes / path length / n_paths / n_decoy from config_train.json
    _ct = samples / "config_train.json"  # written atomically: parallel tasks may be reading it
    _txt = json.dumps(dict(cfg, dataset_name="train"), indent=2)
    if not _ct.exists() or _ct.read_text() != _txt:
        _tmp = _ct.with_suffix(f".tmp{os.getpid()}")
        _tmp.write_text(_txt)
        os.replace(_tmp, _ct)
    if a.data_only:
        return

    # ---- MI + analysis per seed ----
    n_batches = -(-a.samples // a.batch_size)
    for s, run in runs.items():
        rel = run.relative_to(ROOT)
        log = run / "xdist.log"
        if not (run / ".done_mi_xdist").exists():
            notify(f"xdist seed {s}: MI started (about 1.5 h on an A100)")
            t = time.time()
            sh([py, "mi_calc_full_path_long2_61_ext.py", "--exp_dir", rel, "--LLM_ckpt_folder_dir", "LLMout",
                "--vqvae61_ckpt_folder_dir", a.vq_dir, "--dataset_dir", samples, "--output_dir", "mi_out_xdist", "--batch_size", a.batch_size,
                "--sync_interval", 50, "--log_interval", 200, "--plot_interval", 0, "--no_store_samples",
                "--max_batches", n_batches], log)
            (run / ".done_mi_xdist").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
            print(f"   seed {s} MI: {(time.time()-t)/3600:.2f} h", flush=True)
        out = run / "branch_results_xdist.json"
        if not out.exists():
            sh([py, "branch_analysis.py", run / "mi_out_xdist" / "codes.npz", "--out", out], log)
        r = json.load(open(out))
        c = r.get("correct", {}).get("comparisons")
        if c:
            notify(f"xdist seed {s} DONE. acc {r['accuracy_on_mi_set']:.3f}; t4 alt-goaldecoy "
                   f"{c['alt_over_goaldecoy@t4']['diff_debiased_bits']:+.3f}, goaldecoy-startdecoy "
                   f"{c['goaldecoy_over_startdecoy@t4']['diff_debiased_bits']:+.3f} bits")
        else:
            notify(f"xdist seed {s} DONE but no analysis: {r.get('warning', 'see log')} "
                   f"(acc {r['accuracy_on_mi_set']:.3f})")
    notify(f"xdist ALL DONE (seeds {a.seeds}). Results: runs/long_orig_ntp_s*_{a.preset}/branch_results_xdist.json")


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if e.code not in (0, None):
            notify(f"xdist STOPPED: {str(e.code)[:300]}")
        raise
