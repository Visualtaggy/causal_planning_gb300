#!/usr/bin/env python3
"""
[planning_causal] Phase 1 on a multi-GPU node (written for GB300 under Run:ai; works on any CUDA node).

Needs only the trained language models (runs/long_{orig,goaldecoy}_ntp_s{11..15}_full16m with
LLMout/ckpt.pt, configs/, experiment.json). No VQ-VAE checkpoints: the ones needed are retrained.

    python run_gb300.py --check      # 1-minute GPU/software test, run this first
    python run_gb300.py              # everything; safe to re-run, finished work is skipped
    python run_gb300.py --status     # what is done / running / waiting
    python run_gb300.py --collect    # pack all results into results_phase1.tar.gz

Work, in dependency order (each task = one process pinned to one GPU; --per_gpu tasks share a GPU):
  data     CPU only: test graphs for every experiment (done first, once)
  causal   causal_tests.py on every model present                         (~15-30 min each)
  paper    run_layers.py --sources paper, original seeds: the authors' VQ-VAE+MI re-run
           (replication check against branch_results.json; also the VQ-VAE the xdist test needs)
  xdist    run_xdist.py: original models on goal-decoy graphs        (after 'paper' of that seed)
  emb      run_layers.py --sources emb: token embeddings only
  b1       run_layers.py --sources b1: first block only
"""
import argparse, json, os, pathlib, subprocess, sys, tarfile, time

ROOT = pathlib.Path(__file__).resolve().parent
os.chdir(ROOT)
LOGS = ROOT / "logs_gb300"
PY = sys.executable
PRESET = "full16m"
SMOKE = dict(causal=[], layers=[], xdist=[])  # extra args for the CPU smoke test (--smoke)


def runs(variant):
    out = []
    for s in range(11, 16):
        r = ROOT / "runs" / f"long_{variant}_ntp_s{s}_{PRESET}"
        if (r / "LLMout" / "ckpt.pt").exists() and (r / "experiment.json").exists():
            out.append((s, r))
    return out


def tasks(a):
    data_root = a.data_root
    common = ["--data_root", data_root]
    T = []  # (name, cmd, done_path, deps)
    for v in ("orig", "goaldecoy"):
        for s, r in runs(v):
            T.append((f"causal_{v}_s{s}", [PY, "causal_tests.py", "--run", str(r.relative_to(ROOT))] + common + SMOKE["causal"],
                      r / "causal_results.json", []))
    orig_seeds = [s for s, _ in runs("orig")]
    for src in ("paper", "emb", "b1"):
        if src not in a.sources:
            continue
        for s in orig_seeds:
            if src == "b1" and s not in a.b1_seeds:
                continue
            r = ROOT / "runs" / f"long_orig_ntp_s{s}_{PRESET}"
            T.append((f"{src}_s{s}", [PY, "run_layers.py", "--seeds", str(s), "--variant", "orig",
                                      "--sources", src, "--preset", PRESET] + common + SMOKE["layers"],
                      r / f"branch_results_{src}.json", []))
    if "xdist" in a.sources:
        for s in orig_seeds:
            r = ROOT / "runs" / f"long_orig_ntp_s{s}_{PRESET}"
            have_vq = list((r / "vqvae61_out").glob("*.pt"))
            vq = "vqvae61_out" if have_vq else "vqvae61_paper_out"
            deps = [] if have_vq else [f"paper_s{s}"]
            T.append((f"xdist_s{s}", [PY, "run_xdist.py", "--seeds", str(s), "--preset", PRESET,
                                      "--vq_dir", vq] + common + SMOKE["xdist"], r / "branch_results_xdist.json", deps))
    return T


def prepare_data(a):
    """CPU-only data generation, once, before any GPU work (so parallel tasks never race on it)."""
    w = ["--workers", str(a.workers)] if a.workers else []
    steps = []
    for v in ("orig", "goaldecoy"):
        rr = [r for _, r in runs(v) if not (r / "causal_results.json").exists()]
        if rr:
            steps.append([PY, "causal_tests.py", "--run", str(rr[0].relative_to(ROOT)), "--data_only",
                          "--data_root", a.data_root] + w + SMOKE["causal"])
    o = [s for s, _ in runs("orig")]
    if o and any(x in a.sources for x in ("paper", "emb", "b1")):
        steps.append([PY, "run_layers.py", "--seeds", ",".join(map(str, o)), "--variant", "orig", "--preset", PRESET,
                      "--data_only", "--data_root", a.data_root] + w + SMOKE["layers"])
    if o and "xdist" in a.sources:
        steps.append([PY, "run_xdist.py", "--seeds", ",".join(map(str, o)), "--preset", PRESET,
                      "--data_only", "--data_root", a.data_root] + w + SMOKE["xdist"])
    LOGS.mkdir(exist_ok=True)
    for cmd in steps:
        print("== data:", " ".join(cmd[1:3]), flush=True)
        with open(LOGS / "data.log", "a") as f:
            subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT, env=env_for(None))


def env_for(gpu):
    e = dict(os.environ, PYTHONUNBUFFERED="1")
    if gpu is not None:
        e["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if os.environ.get("PC_NO_COMPILE"):
        e["PC_NO_COMPILE"] = "1"
    return e


def status(a):
    T = tasks(a)
    for name, _, done, deps in T:
        st = "done" if done.exists() else ("running" if (LOGS / f"{name}.running").exists() else "waiting")
        print(f"  {st:8s} {name}" + (f"   (needs {', '.join(deps)})" if deps and st == "waiting" else ""))
    n = sum(d.exists() for _, _, d, _ in T)
    print(f"{n}/{len(T)} done")


def collect(a):
    out = ROOT / "results_phase1.tar.gz"
    with tarfile.open(out, "w:gz") as tf:
        for r in sorted((ROOT / "runs").glob(f"long_*_{PRESET}")):
            for pat in ("causal_results.json", "causal_summary.txt", "branch_results*.json"):
                for f in r.glob(pat):
                    tf.add(f, arcname=str(f.relative_to(ROOT)))
        for f in LOGS.glob("*.log"):
            tf.add(f, arcname=str(f.relative_to(ROOT)))
    print(f"== wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


def check():
    import torch
    print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
    if not torch.cuda.is_available():
        sys.exit("!! no GPU visible")
    n = torch.cuda.device_count()
    for i in range(n):
        print(f"  gpu{i}: {torch.cuda.get_device_name(i)}  capability {torch.cuda.get_device_capability(i)}")
    print("  compiled for:", torch.cuda.get_arch_list())
    x = torch.randn(4, 12, 128, 64, device="cuda", dtype=torch.bfloat16)
    y = torch.nn.functional.scaled_dot_product_attention(x, x, x, is_causal=True)
    torch.cuda.synchronize()
    print("  bf16 attention OK", tuple(y.shape))
    from model import GPT, GPTConfig
    m = GPT(GPTConfig(block_size=128, vocab_size=64, n_layer=2, n_head=4, n_embd=128)).cuda()
    ids = torch.randint(1, 60, (8, 100), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        m.hidden_states(ids, torch.ones_like(ids))
    print("  model forward OK")
    try:
        mc = torch.compile(m)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mc(ids, attention_mask=torch.ones_like(ids))
        print("  torch.compile OK")
    except Exception as e:
        print(f"  torch.compile FAILED ({type(e).__name__}): run with  PC_NO_COMPILE=1 python run_gb300.py")
    for mod in ("numpy", "scipy", "tqdm", "matplotlib", "networkx", "h5py", "orjson", "yaml", "transformers"):
        try:
            __import__(mod)
        except Exception:
            print(f"  !! missing python package: {mod}  (run: bash gb300_setup.sh)")
    for v in ("orig", "goaldecoy"):
        print(f"  models found ({v}):", [s for s, _ in runs(v)])
    print("== check done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, default=None, help="default: all visible GPUs")
    ap.add_argument("--per_gpu", type=int, default=2, help="tasks sharing one GPU (these models are small)")
    ap.add_argument("--sources", default="paper,xdist,emb,b1", help="which layer/xdist experiments (causal always runs)")
    ap.add_argument("--b1_seeds", default="11,12,13")
    ap.add_argument("--data_root", default=str(ROOT / "pc_data"))
    ap.add_argument("--workers", type=int, default=None, help="CPU workers for data generation")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="developer test on tiny CPU runs (preset smoke)")
    a = ap.parse_args()
    global PRESET
    if a.smoke:
        PRESET = "smoke"
        SMOKE.update(causal=["--n", "600", "--keep_incorrect", "--probe_steps", "20", "--patch_n", "100", "--batch", "128"],
                     layers=["--vq_iters", "20", "--mi_samples", "256", "--batch_size", "64"],
                     xdist=["--samples", "256", "--batch_size", "64"])
    a.sources = [s for s in a.sources.split(",") if s]
    a.b1_seeds = [int(s) for s in a.b1_seeds.split(",") if s]
    if a.check:
        return check()
    if a.status:
        return status(a)
    if a.collect:
        return collect(a)
    import torch
    G = a.gpus or torch.cuda.device_count()
    if G < 1 and not a.smoke:
        sys.exit("!! no GPU visible (python run_gb300.py --check)")
    LOGS.mkdir(exist_ok=True)
    for f in LOGS.glob("*.running"):
        f.unlink()
    t0 = time.time()
    prepare_data(a)
    pending = [t for t in tasks(a) if not t[2].exists()]
    print(f"== {len(pending)} tasks on {G} GPU(s) x {a.per_gpu}; data ready ({(time.time()-t0)/60:.0f} min)", flush=True)
    slots = {(g, k): None for g in range(G) for k in range(a.per_gpu)}
    done_names = {t[0] for t in tasks(a) if t[2].exists()}
    all_names = {t[0] for t in tasks(a)}
    failed = set()
    for t in list(pending):  # dependency that is neither scheduled nor done -> cannot run
        if any(d not in all_names for d in t[3]):
            pending.remove(t); failed.add(t[0])
            print(f"!! skipped {t[0]}: needs {t[3]} (add 'paper' to --sources)", flush=True)
    while pending or any(slots.values()):
        for key, cur in list(slots.items()):
            if cur is not None and cur[1].poll() is not None:
                name, p, done, f = cur
                f.close()
                (LOGS / f"{name}.running").unlink(missing_ok=True)
                if p.returncode == 0 and done.exists():
                    done_names.add(name)
                    print(f"   done   {name}  ({(time.time()-t0)/3600:.1f} h)", flush=True)
                else:
                    failed.add(name)
                    print(f"!! FAILED {name} (exit {p.returncode}); see {LOGS / (name + '.log')}", flush=True)
                slots[key] = None
        for key in slots:
            if slots[key] is not None:
                continue
            ready = [t for t in pending if all(d in done_names for d in t[3])]
            blocked = [t for t in pending if any(d in failed for d in t[3])]
            for t in blocked:
                pending.remove(t)
                failed.add(t[0])
                print(f"!! skipped {t[0]}: dependency failed", flush=True)
            if not ready:
                break
            name, cmd, done, _ = ready[0]
            pending.remove(ready[0])
            f = open(LOGS / f"{name}.log", "a")
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env_for(key[0]))
            (LOGS / f"{name}.running").write_text(f"gpu {key[0]} pid {p.pid}")
            slots[key] = (name, p, done, f)
            print(f"   start  {name} on gpu {key[0]}", flush=True)
        if pending and not any(slots.values()) and not [t for t in pending if all(d in done_names for d in t[3])]:
            for t in pending:
                failed.add(t[0]); print(f"!! skipped {t[0]}: dependency failed", flush=True)
            pending = []
        time.sleep(10)
    print(f"== finished in {(time.time()-t0)/3600:.1f} h; failed: {sorted(failed) or 'none'}", flush=True)
    collect(a)


if __name__ == "__main__":
    main()
