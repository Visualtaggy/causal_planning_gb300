#!/usr/bin/env python3
"""
Branch-awareness analysis on per-sample VQ-VAE codes (codes.npz from mi_calc_full_path_ext.py).

With H = prefix code, for each comparison path X:
  MI(H;X)    plug-in estimate in bits (identical to the authors' StreamingInfo estimator)
  null       mean MI after shuffling X across samples (the estimator's bias floor)
  MI - null  debiased MI
  CI         paired half-sample subsampling (without replacement, per-replicate null).
             Bootstrap-with-replacement is avoided: duplicated samples inflate plug-in MI.

Paths, on correctly solved samples (the paper's setting):
  alt          correct path the model did NOT output        start+goal connected
  chosen       correct path the model output
  startdecoyK  start-side decoys (paper's control)          start-connected only
  goaldecoyK   goal-side decoys (new control)               goal-connected only
  goaldecoyK_rev  same, opposite orientation
  clutter_rand     a random node on no path (separate block, samples that have one)
  clutter_neargoal a no-path node adjacent to a goal neighbour (2 hops from the goal)

Headline comparisons (debiased MI, paired CIs on the difference):
  paper_ratio_alt_over_startdecoy  -> reproduces paper Table 1
  alt_over_goaldecoy               -> ~1 (diff ~0) => "branch awareness" is goal-connectedness
  goaldecoy_over_startdecoy        -> >1 => prefix codes favour goal-connected structure

Usage:
  python branch_analysis.py runs/<exp>/mi_out/codes.npz [--out results.json] [--reps 200] [--null 50]

PF-Long (no path VQ-VAE; raw node id per position, as in the authors' PF-Long script):
every quantity is reported per position t1..t4 (t4 = goal neighbour for alt and goaldecoy).
"""
import argparse, json
import numpy as np


def mi_bits(x, y):
    """Plug-in MI in bits for two non-negative integer arrays (codes / node ids)."""
    x = np.asarray(x, dtype=np.int64); y = np.asarray(y, dtype=np.int64)
    nx, ny = int(x.max()) + 1, int(y.max()) + 1
    joint = np.bincount(x * ny + y, minlength=nx * ny).reshape(nx, ny)
    joint = joint[joint.sum(1) > 0][:, joint.sum(0) > 0].astype(float)
    pxy = joint / joint.sum()
    px = pxy.sum(1, keepdims=True)
    py = pxy.sum(0, keepdims=True)
    nz = pxy > 0
    return float((pxy[nz] * np.log2(pxy[nz] / (px @ py)[nz])).sum())


def analyse_all(H, paths, rng, n_null, n_rep):
    n = len(H)
    res = {}
    for k, X in paths.items():
        mi = mi_bits(H, X)
        nulls = np.array([mi_bits(H, rng.permutation(X)) for _ in range(n_null)])
        res[k] = dict(mi=mi, null_mean=float(nulls.mean()), null_p95=float(np.percentile(nulls, 95)),
                      mi_debiased=mi - float(nulls.mean()),
                      above_null=bool(mi > np.percentile(nulls, 95)), n=int(n))
    reps = {k: [] for k in paths}
    m = n // 2
    for _ in range(n_rep):
        idx = rng.choice(n, m, replace=False)        # same half-sample for every path => paired
        Hs = H[idx]
        for k, X in paths.items():
            Xs = X[idx]
            reps[k].append(mi_bits(Hs, Xs) - mi_bits(Hs, rng.permutation(Xs)))
    reps = {k: np.array(v) for k, v in reps.items()}
    for k in paths:
        res[k]["debiased_ci95_halfsample"] = [float(np.percentile(reps[k], 2.5)),
                                              float(np.percentile(reps[k], 97.5))]
    return res, reps


def compare(ra, rb, reps_a, reps_b):
    raw = ra["mi"] / rb["mi"] if rb["mi"] > 0 else float("nan")
    # a debiased ratio is only meaningful when the denominator is significantly above its null
    deb = ra["mi_debiased"] / rb["mi_debiased"] if rb["above_null"] and rb["mi_debiased"] > 0 else float("nan")
    diff = reps_a - reps_b
    lo, hi = float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))
    return {"ratio_raw": raw, "ratio_debiased": deb,
            "diff_debiased_bits": ra["mi_debiased"] - rb["mi_debiased"],
            "diff_ci95_halfsample": [lo, hi],
            "diff_excludes_zero": bool(lo > 0 or hi < 0)}


COMPARISONS = {"paper_ratio_alt_over_startdecoy": ("alt", "startdecoy1"),
               "alt_over_goaldecoy": ("alt", "goaldecoy1"),
               "goaldecoy_over_startdecoy": ("goaldecoy1", "startdecoy1")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("codes")
    ap.add_argument("--out", default=None)
    ap.add_argument("--reps", type=int, default=200, help="half-sample replicates")
    ap.add_argument("--null", type=int, default=50, help="shuffles for the null")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all_samples", action="store_true", help="also analyse all samples")
    a = ap.parse_args()

    d = np.load(a.codes)
    rng = np.random.default_rng(a.seed)
    which = d["which_correct"]
    acc = float((which > 0).mean())
    out = {"codes": a.codes, "n_samples": int(len(which)), "accuracy_on_mi_set": acc,
           "K_prefix": int(d["K_prefix"]), "K_path": int(d["K_path"])}
    if (which > 0).sum() < 50:
        out["warning"] = ("fewer than 50 correctly solved samples: model not trained enough "
                          "for a meaningful branch analysis")

    extra = sorted(f for f in d.files if f.startswith(("startdecoy", "goaldecoy")))
    clutter_keys = [k for k in ("clutter_rand", "clutter_neargoal") if k in d.files]

    def build(mask, with_clutter=None):
        H, w = d["H"][mask], which[mask]
        paths = {}
        if (w > 0).all():
            ww = w[:, None] if d["correct1"].ndim == 2 else w
            paths["alt"] = np.where(ww == 1, d["correct2"][mask], d["correct1"][mask])
            paths["chosen"] = np.where(ww == 1, d["correct1"][mask], d["correct2"][mask])
        else:
            paths["correct1"], paths["correct2"] = d["correct1"][mask], d["correct2"][mask]
        for k in extra:
            paths[k] = d[k][mask]
        # PF-Long dumps raw node ids per position (N, T): analyse each position separately
        positions = [None]
        if any(v.ndim == 2 for v in paths.values()):
            T = next(v.shape[1] for v in paths.values() if v.ndim == 2)
            positions = list(range(1, T + 1))
            paths = {f"{k}@t{t}": v[:, t - 1] for k, v in paths.items() for t in positions}
        if with_clutter:
            paths[with_clutter] = d[with_clutter][mask]
        return H, paths, positions

    def run(mask, with_clutter=None):
        H, paths, positions = build(mask, with_clutter)
        res, reps = analyse_all(H, paths, rng, a.null, a.reps)
        comps = {}
        for t in positions:
            sfx = "" if t is None else f"@t{t}"
            pairs = dict(COMPARISONS)
            if with_clutter:
                pairs = {f"{x}_over_{with_clutter}": (x, with_clutter) for x in ("alt", "startdecoy1", "goaldecoy1")}
            for name, (x, y) in pairs.items():
                xs = x + sfx
                ys = y if y == with_clutter else y + sfx
                if xs in res and ys in res:
                    comps[name + sfx] = compare(res[xs], res[ys], reps[xs], reps[ys])
        return {"mi": res, "comparisons": comps}

    subsets = {"correct": which > 0}
    if a.all_samples:
        subsets["all"] = np.ones_like(which, dtype=bool)
    for ck in clutter_keys:  # clutter baselines: correctly solved samples that have such a node
        subsets[ck] = (which > 0) & (d[ck] >= 0)

    for sname, mask in subsets.items():
        if mask.sum() < 20:
            out[sname] = {"skipped": f"only {int(mask.sum())} samples"}
            continue
        out[sname] = run(mask, with_clutter=sname if sname in clutter_keys else None)

    print(f"\n{a.codes}\n  samples={out['n_samples']}  accuracy={acc:.3f}  "
          f"K_prefix={out['K_prefix']}  K_path={out['K_path']}")
    if "warning" in out:
        print("  WARNING:", out["warning"])
    for sname in subsets:
        blk = out[sname]
        if "mi" not in blk:
            print(f"\n  [{sname} samples] skipped: {blk['skipped']}")
            continue
        print(f"\n  [{sname} samples]  {'path':<16}{'MI':>8}{'null':>8}{'MI-null':>9}   debiased 95% CI    >null?")
        for k, r in blk["mi"].items():
            if sname in clutter_keys and k != sname:
                continue  # clutter block: show the clutter row; path rows are in the comparisons
            c = r["debiased_ci95_halfsample"]
            print(f"  {'':<17}{k:<16}{r['mi']:8.4f}{r['null_mean']:8.4f}{r['mi_debiased']:9.4f}   "
                  f"[{c[0]:+.3f},{c[1]:+.3f}]   {'yes' if r['above_null'] else 'NO'}")
        for k, r in blk["comparisons"].items():
            c = r["diff_ci95_halfsample"]
            rd = (f"{r['ratio_debiased']:.3f}" if np.isfinite(r['ratio_debiased'])
                  else "n/a(denominator ~ null)")
            print(f"  {k:<36} raw={r['ratio_raw']:.3f} debiased={rd} "
                  f"diff={r['diff_debiased_bits']:+.4f} bits CI[{c[0]:+.4f},{c[1]:+.4f}]"
                  f"{'  *' if r['diff_excludes_zero'] else ''}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=2)
        print(f"\n  saved -> {a.out}")


if __name__ == "__main__":
    main()
