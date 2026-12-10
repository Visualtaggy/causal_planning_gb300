#!/usr/bin/env python3
"""
Where is the batch, and when will it finish?    python status.py

Timings are A100-80GB measurements from the first runs (LM 7.45 s/iter, VQ-VAE ~2 h,
MI from the progress bar). Times are printed in US Pacific time.
"""
import datetime, json, os, pathlib, re

ROOT = pathlib.Path(__file__).resolve().parent
SEC_PER_LM_ITER, VQ_H, MI_H_PER_500K = 7.45, 2.0, 1.6


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (OSError, TypeError):
        return False


def remaining_hours(exp):
    run = ROOT / "runs" / exp
    done = lambda s: (run / f".done_{s}").exists()
    try:
        meta = json.load(open(run / "experiment.json"))
        iters = meta["lm_max_iters"]
        mi_h = MI_H_PER_500K * (meta.get("mi_samples") or 1_000_000) / 500_000
    except Exception:
        iters, mi_h = 2000, MI_H_PER_500K
    vq_iters = 60000
    log = (run / "pipeline.log").read_text(errors="ignore") if (run / "pipeline.log").exists() else ""
    if (run / "branch_results.json").exists():
        return "finished", 0.0
    if not done("lm"):
        it = [int(x) for x in re.findall(r"iter (\d+): loss", log)]
        i = it[-1] if it else 0
        return f"training, step {i}/{iters}", (iters - i) * SEC_PER_LM_ITER / 3600 + VQ_H + mi_h
    if not (done("vqvae61") or done("vqvae_path")):
        it = [int(x) for x in re.findall(r"Iter: (\d+),", log)]
        i = it[-1] if it else 0
        return f"VQ-VAE, step {i}/{vq_iters}", (vq_iters - i) / vq_iters * VQ_H + mi_h
    m = re.findall(r"(\d+)/(\d+) \[[\d:]+<([\d:]+)", log)
    if m and not done("mi"):
        b, n, rem = m[-1]
        p = [int(x) for x in rem.split(":")][::-1]
        return f"MI, batch {b}/{n}", sum(v * 60 ** k for k, v in enumerate(p)) / 3600
    return "analysis", 0.05


def full_hours(exp):
    run = ROOT / "runs" / exp
    try:
        meta = json.load(open(run / "experiment.json"))
        return meta["lm_max_iters"] * SEC_PER_LM_ITER / 3600 + VQ_H + MI_H_PER_500K * (meta.get("mi_samples") or 1_000_000) / 500_000
    except Exception:
        return 2000 * SEC_PER_LM_ITER / 3600 + VQ_H + MI_H_PER_500K


def main():
    try:
        st = json.load(open(ROOT / "batch_status.json"))
    except Exception:
        print("No batch has started here yet.")
        return
    exps, state = st["experiments"], st["state"]
    running = state == "running" and alive(st.get("pid"))
    print(f"Batch: {'RUNNING' if running else state.upper() if state != 'running' else 'STOPPED (crashed?)'}")
    total = 0.0
    for e in exps:
        if (ROOT / "runs" / e / "branch_results.json").exists():
            print(f"  [done]    {e}")
        elif e == st.get("current"):
            stage, h = remaining_hours(e)
            total += h
            print(f"  [now]     {e}: {stage}, ~{h:.1f} h left")
        else:
            h = full_hours(e)
            total += h
            print(f"  [queued]  {e}: ~{h:.1f} h")
    if running:
        now = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=8)
        fin = now + datetime.timedelta(hours=total)
        print(f"Estimated finish: ~{fin:%a %I:%M %p} Pacific ({total:.1f} h from now)")


if __name__ == "__main__":
    main()
