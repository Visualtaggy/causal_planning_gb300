#!/usr/bin/env python3
"""
Run several experiments back to back (each via run_pipeline.py), then stop.

    python run_batch.py --exps long:goaldecoy:ntp:12,long:orig:ntp:12 --preset colab --data_root /workspace/pc_data

Writes batch_status.json (running / failed / done) for monitor.py and status.py.
Re-running the same command resumes: finished experiments are skipped by run_pipeline.
"""
import argparse, json, os, pathlib, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parent
STATUS = ROOT / "batch_status.json"


def exp_name(task, variant, objective, seed, preset):
    return f"{task}_{variant}_{objective}_s{seed}_{preset}"


def parse(exps, preset):
    out = []
    for e in exps.split(","):
        task, variant, objective, seed = e.strip().split(":")
        out.append(dict(task=task, variant=variant, objective=objective, seed=int(seed),
                        name=exp_name(task, variant, objective, seed, preset)))
    return out


def write_status(**kw):
    kw["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS.write_text(json.dumps(kw, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", required=True, help="comma list of task:variant:objective:seed")
    ap.add_argument("--preset", default="colab")
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--pipeline_args", default="", help="extra args passed to run_pipeline.py, space separated")
    a = ap.parse_args()
    exps = parse(a.exps, a.preset)
    names = [e["name"] for e in exps]
    for i, e in enumerate(exps):
        write_status(state="running", current=e["name"], index=i, experiments=names, pid=os.getpid())
        cmd = [sys.executable, "run_pipeline.py", "--task", e["task"], "--variant", e["variant"],
               "--objective", e["objective"], "--seed", str(e["seed"]), "--preset", a.preset]
        if a.data_root:
            cmd += ["--data_root", a.data_root]
        cmd += [x for x in a.pipeline_args.split() if x]
        print(f"\n######## [{i + 1}/{len(exps)}] {e['name']} ########", flush=True)
        rc = subprocess.call(cmd, cwd=ROOT)
        if rc != 0:
            write_status(state="failed", current=e["name"], index=i, experiments=names, pid=os.getpid())
            sys.exit(f"experiment {e['name']} failed (exit {rc})")
    write_status(state="done", current=None, index=len(exps), experiments=names, pid=os.getpid())
    print("\n######## batch finished ########", flush=True)


if __name__ == "__main__":
    main()
