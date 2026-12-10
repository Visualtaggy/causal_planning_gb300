import sys, subprocess, json, numpy as np
rng = np.random.default_rng(1); N = 20000; K = 64
alt = rng.integers(3, 30, N); gd = rng.integers(3, 30, N); sd = rng.integers(3, 30, N); ch = rng.integers(3, 30, N)
# H = noisy hash of (alt, goaldecoy): backward-chaining world. start decoy invisible.
H = np.where(rng.random(N) < 0.6, (alt * 7 + gd * 13) % K, rng.integers(0, K, N))
which = np.where(rng.random(N) < 0.5, 1, 2)
c1 = np.where(which == 1, ch, alt); c2 = np.where(which == 1, alt, ch)
np.savez("/tmp/planted.npz", H=H, correct1=c1, correct2=c2, which_correct=which, model_out=ch,
         startdecoy1=sd, goaldecoy1=gd, goaldecoy1_rev=gd, K_prefix=np.array(K), K_path=np.array(-1))
# per-position (PF-Long style) version: signal only at t4
P = lambda x: np.stack([rng.integers(3, 30, N), rng.integers(3, 30, N), rng.integers(3, 30, N), x], 1)
np.savez("/tmp/planted_long.npz", H=H, correct1=P(c1), correct2=P(c2), which_correct=which, model_out=P(ch),
         startdecoy1=P(sd), goaldecoy1=P(gd), goaldecoy1_rev=P(gd)[:, ::-1], K_prefix=np.array(K), K_path=np.array(-1))
for f in ["/tmp/planted.npz", "/tmp/planted_long.npz"]:
    subprocess.run([sys.executable, sys.argv[1] + "/branch_analysis.py", f, "--reps", "60", "--null", "20", "--out", f + ".json"], check=True)
r = json.load(open("/tmp/planted.npz.json"))["correct"]["comparisons"]
assert r["goaldecoy_over_startdecoy"]["diff_excludes_zero"] and r["goaldecoy_over_startdecoy"]["diff_debiased_bits"] > 0
assert r["paper_ratio_alt_over_startdecoy"]["diff_excludes_zero"]
assert not r["alt_over_goaldecoy"]["diff_excludes_zero"], "alt and goal-decoy carry equal planted info"
rl = json.load(open("/tmp/planted_long.npz.json"))["correct"]["comparisons"]
assert rl["goaldecoy_over_startdecoy@t4"]["diff_excludes_zero"] and not rl["goaldecoy_over_startdecoy@t1"]["diff_excludes_zero"]
print("PASS: planted backward-chaining signal detected; alt~goal; position-specific in PF-Long format")

# ---- clutter baseline: planted "graph content" world -------------------------------------
# H encodes every node equally (incl. clutter) => paths ~ clutter (no * on clutter comparisons)
rng = np.random.default_rng(2); N = 20000
P4 = lambda: rng.integers(3, 30, (N, 4))
alt, sd, gd, ch = P4(), P4(), P4(), P4()
cr = rng.integers(3, 30, N); cn = np.where(rng.random(N) < 0.7, rng.integers(3, 30, N), -1)
# H depends on one alt node and the random clutter node equally
H = np.where(rng.random(N) < 0.6, (alt[:, 3] * 3 + cr * 11) % 64, rng.integers(0, 64, N))
which = np.ones(N, dtype=int)
np.savez("/tmp/planted_clutter.npz", H=H, correct1=ch, correct2=alt, which_correct=which, model_out=ch,
         startdecoy1=sd, goaldecoy1=gd, goaldecoy1_rev=gd[:, ::-1], clutter_rand=cr, clutter_neargoal=cn,
         K_prefix=np.array(64), K_path=np.array(-1))
subprocess.run([sys.executable, sys.argv[1] + "/branch_analysis.py", "/tmp/planted_clutter.npz", "--reps", "40",
                "--null", "10", "--out", "/tmp/planted_clutter.json"], check=True, capture_output=True)
rc = json.load(open("/tmp/planted_clutter.json"))
c = rc["clutter_rand"]["comparisons"]
assert not c["alt_over_clutter_rand@t4"]["diff_excludes_zero"], "alt@t4 and clutter carry equal planted info"
assert c["startdecoy1_over_clutter_rand@t4"]["diff_excludes_zero"] and c["startdecoy1_over_clutter_rand@t4"]["diff_debiased_bits"] < 0
assert rc["clutter_neargoal"]["mi"]["clutter_neargoal"]["n"] < N
print("PASS: clutter baseline (paired comparisons, masking of missing clutter)")
