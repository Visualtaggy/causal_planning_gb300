#!/usr/bin/env python3
"""
One-command driver for the full branch-awareness pipeline (authors' scripts + our controls).

    python run_pipeline.py --task long --variant goaldecoy --objective ntp --seed 11 --preset colab

Stages (run in order; finished stages are skipped, so just re-run after a disconnect):
  configs  -> make_configs.py
  data     -> data/path_finding/path_finding_generate_multi_cpu.py  (deterministic; cheap to regenerate)
  lm       -> path_finding_llm_train.py        (auto-resumes from ckpt.pt)
  vq       -> short: vqvae1 -> vqvae2 -> path VQ-VAE ;  long: vqvae61
  mi       -> mi_calc_full_path_ext.py / mi_calc_full_path_long2_61_ext.py
  analyze  -> branch_analysis.py  -> runs/<exp>/branch_results.json

Use --stages lm,vq to run a subset. --data_root puts datasets on fast local disk
(e.g. /content/pc_data on Colab) while checkpoints/results stay under runs/ (put the repo on Drive).
"""
import argparse, json, os, pathlib, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parent
STAGES = ["configs", "data", "lm", "vq", "mi", "analyze"]


def sh(cmd, log=None):
    print(f"\n$ {' '.join(map(str, cmd))}", flush=True)
    t = time.time()
    if log:
        with open(log, "a") as f:
            p = subprocess.Popen(list(map(str, cmd)), cwd=ROOT, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                f.write(line)
                f.flush()  # keep the log current for status.py
                if not line.startswith(("Overriding", "Batch ")) and "it/s]" not in line:
                    sys.stdout.write(line)
            p.wait()
            rc = p.returncode
    else:
        rc = subprocess.call(list(map(str, cmd)), cwd=ROOT)
    if rc != 0:
        sys.exit(f"\n!! stage failed (exit {rc}) after {time.time()-t:.0f}s: {' '.join(map(str, cmd))}"
                 + (f"\n   full log: {log}" if log else ""))
    print(f"   done in {(time.time()-t)/60:.1f} min", flush=True)


def usable_cpus():
    """CPUs this container may actually use. os.cpu_count() reports the whole host on
    RunPod-style containers (e.g. 128 on a 16-vCPU pod); the cgroup quota is the real limit."""
    try:
        q, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            return max(1, int(int(q) / int(period)))
    except Exception:
        pass
    try:
        q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        period = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if q > 0:
            return max(1, q // period)
    except Exception:
        pass
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        return os.cpu_count() or 1


def done(run, stage):
    return (ROOT / run / f".done_{stage}").exists()


def mark(run, stage):
    (ROOT / run / f".done_{stage}").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["short", "long"], required=True)
    ap.add_argument("--variant", choices=["orig", "goaldecoy"], default="orig")
    ap.add_argument("--objective", choices=["ntp", "mtp"], default="ntp")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--preset", choices=["smoke", "colab", "full16m", "paper"], default="colab")
    ap.add_argument("--stages", default="all", help="comma list of " + ",".join(STAGES))
    ap.add_argument("--data_root", default=None, help="dataset root (default: runs/)")
    ap.add_argument("--max_iters", type=int, default=None, help="override LM iterations")
    ap.add_argument("--full_schedule", action="store_true", help="see make_configs.py")
    ap.add_argument("--lm_overrides", default="", help="extra --key=value args for the LM trainer, space separated")
    ap.add_argument("--mi_batches", type=int, default=None, help="cap MI batches (default: whole mi split)")
    ap.add_argument("--workers", type=int, default=None, help="data generation processes")
    ap.add_argument("--force", default="", help="comma list of stages to redo even if done")
    a = ap.parse_args()

    stages = STAGES if a.stages == "all" else a.stages.split(",")
    force = set(filter(None, a.force.split(",")))
    py = sys.executable

    # ---- configs (always regenerated: cheap, keeps paths in sync) ----
    data_dir = None
    if a.data_root:
        data_dir = str(pathlib.Path(a.data_root) / f"data_{a.task}_{a.variant}_{a.preset}")
    cmd = [py, "make_configs.py", "--task", a.task, "--variant", a.variant, "--objective", a.objective,
           "--seed", a.seed, "--preset", a.preset]
    if data_dir:
        cmd += ["--data_dir", data_dir]
    if a.max_iters:
        cmd += ["--max_iters", a.max_iters]
    if a.full_schedule:
        cmd += ["--full_schedule"]
    out = subprocess.run(list(map(str, cmd)), cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"!! make_configs.py failed:\n{out.stdout}\n{out.stderr}")
    exp = out.stdout.strip().splitlines()[-1]
    run = f"runs/{exp}"
    meta = json.load(open(ROOT / run / "experiment.json"))
    cfg = f"{run}/configs"
    log = ROOT / run / "pipeline.log"
    print(f"== experiment {exp}\n   run dir : {ROOT / run}\n   data    : {meta['samples_dir']}\n"
          f"   LM iters: {meta['lm_max_iters']} (LR schedule {meta['lm_schedule_iters']})")
    for s in force:
        f = ROOT / run / f".done_{s}"
        if f.exists():
            f.unlink()

    # ---- data ----
    if "data" in stages:
        samples = pathlib.Path(meta["samples_dir"])
        samples = samples if samples.is_absolute() else ROOT / samples
        for c in meta["data_configs"]:
            split = json.load(open(c if os.path.isabs(c) else ROOT / c))["dataset_name"]
            jl = samples / f"{split}.jsonl"
            want = json.load(open(c if os.path.isabs(c) else ROOT / c))["dataset_size"]
            if jl.exists() and (samples / f"config_{split}.json").exists():
                with open(jl, "rb") as f:
                    have = sum(1 for _ in f)
                if have == want:
                    print(f"   data/{split}: present ({have} samples)")
                    continue
            gen = [py, "data/path_finding/path_finding_generate_multi_cpu.py", "--config", c,
                   "--skip-block-analysis", "--no-visualize"]
            gen += ["--num-workers", a.workers or usable_cpus()]
            sh(gen)

    # ---- LM ----
    if "lm" in stages and (not done(run, "lm") or "lm" in force):
        ckpt = ROOT / run / "LLMout" / "ckpt.pt"
        cmd = [py, "path_finding_llm_train.py", meta["llm_config"]]
        if ckpt.exists() and "lm" not in force:
            print("   found LM checkpoint -> resuming")
            cmd.append("--init_from=resume")
        cmd += [x for x in a.lm_overrides.split() if x]
        sh(cmd, log)
        mark(run, "lm")
    elif "lm" in stages:
        print("   lm: done")

    # ---- VQ-VAEs ----
    if "vq" in stages:
        jobs = ([("vqvae1", "path_finding_vqvae1_train.py"), ("vqvae2", "path_finding_vqvae2_train.py"),
                 ("vqvae_path", "path_vqvae_train.py")] if a.task == "short"
                else [("vqvae61", "path_finding_vqvae61_train.py")])
        for name, script in jobs:
            if done(run, name) and name not in force and "vq" not in force:
                print(f"   {name}: done")
                continue
            sh([py, script, "--config", f"{cfg}/{name}.json"], log)
            mark(run, name)

    # ---- MI ----
    if "mi" in stages and (not done(run, "mi") or "mi" in force):
        common = ["--exp_dir", run, "--LLM_ckpt_folder_dir", "LLMout", "--dataset_dir", meta["samples_dir"],
                  "--output_dir", "mi_out", "--batch_size", meta["mi_batch_size"], "--sync_interval", 50,
                  "--log_interval", 200, "--plot_interval", 0, "--no_store_samples"]
        mi_batches = a.mi_batches
        if mi_batches is None and meta.get("mi_samples"):
            mi_batches = -(-meta["mi_samples"] // meta["mi_batch_size"])  # ceil
        if mi_batches:
            common += ["--max_batches", mi_batches]
        script = "mi_calc_full_path_ext.py" if a.task == "short" else "mi_calc_full_path_long2_61_ext.py"
        sh([py, script] + common, log)
        mark(run, "mi")
    elif "mi" in stages:
        print("   mi: done")

    # ---- analysis ----
    if "analyze" in stages:
        codes = ROOT / run / "mi_out" / "codes.npz"
        if not codes.exists():
            sys.exit("no codes.npz yet - run the mi stage first")
        sh([py, "branch_analysis.py", codes, "--out", ROOT / run / "branch_results.json"])
        print(f"\n== results: {ROOT / run / 'branch_results.json'}")


if __name__ == "__main__":
    main()
