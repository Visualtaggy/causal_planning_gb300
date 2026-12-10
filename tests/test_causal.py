"""Checks for causal_tests.py: probe recovers planted signal; patching at layer 0 equals the
intervened run; edited-edge token positions are right.   python tests/test_causal.py <run_dir> <jsonl>"""
import sys, json, math, random, pathlib, torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import causal_tests as C

torch.manual_seed(0)
# 1. planted signal: y linearly decodable from X
N, D, K = 3000, 64, 20
y = torch.randint(1, K, (N, 2)); y[:, 1] = torch.randint(1, K, (N,))
E = torch.randn(K, D)
X = E[y[:, 0]] + 0.5 * torch.randn(N, D)          # target 0 encoded, target 1 not
P = C.fit_probe(X[:2000], y[:2000], X[2000:2500], y[2000:2500], K, "cpu", (1e-3, 1e-2, 1e-1, 1.0), 200)
r = C.eval_probe(P, X[2500:], y[2500:], C.label_prior(y[:2000], K))
print("planted:", r)
assert r[0]["bits"] > 3.0 and abs(r[1]["bits"]) < 0.2, r

# 2./3. patching equivalence on a real (smoke) model
run, jl = pathlib.Path(sys.argv[1]), sys.argv[2]
meta = json.load(open(run / "experiment.json")); mn = meta["max_nodes"]
m = C.load_lm(run, "cpu"); tok = C.Tok(mn)
S = [json.loads(l) for l in open(jl)][:16]
pr_c, pr_i, eis = [], [], []
for i, s in enumerate(S):
    a, b = C.path_edge(s["correct_paths"][1], 4)
    ei = C.edge_index(s["edges"], a, b); assert ei >= 0
    used = {x for e in s["edges"] for x in e.split("-")}
    free = [str(x) for x in range(3, mn + 1) if str(x) not in used][:2]
    E2 = list(s["edges"]); E2[ei] = f"{free[0]}-{free[1]}"
    pr_c.append(tok.prompt(s["edges"])); pr_i.append(tok.prompt(E2)); eis.append((ei, {a, b}, free))
suf = [[1, int(s["correct_paths"][0][1])] for s in S]
ids_c, mask_c, off, L = C.batchify(pr_c, suf); ids_i, mask_i, _, _ = C.batchify(pr_i, suf)
ei = torch.tensor([e[0] for e in eis])
epos = torch.stack([off + 3 * ei, off + 3 * ei + 1], 1)
for r_, (e, ab, fr) in enumerate(eis):
    assert {str(ids_c[r_, epos[r_, 0]].item()), str(ids_c[r_, epos[r_, 1]].item())} == ab
    assert {str(ids_i[r_, epos[r_, 0]].item()), str(ids_i[r_, epos[r_, 1]].item())} == set(fr)
assert (ids_c != ids_i).sum() == 2 * len(S)
pos = torch.tensor([[L - 1, L, L + 1]] * len(S))
vals = C.residual_at(m, ids_i, mask_i, epos)
full = C.run_lm(m, ids_i, mask_i, collect_pos=pos, logits_pos=pos[:, 1])
p0 = C.run_lm(m, ids_c, mask_c, collect_pos=pos, patch=(0, epos, vals[0]), logits_pos=pos[:, 1])
cl = C.run_lm(m, ids_c, mask_c, collect_pos=pos, logits_pos=pos[:, 1])
d0 = (p0["hs"] - full["hs"]).abs().max().item(); dc = (cl["hs"] - full["hs"]).abs().max().item()
print(f"patch@0 vs intervened max diff {d0:.2e}; clean vs intervened {dc:.2e}")
assert d0 < 1e-4 and dc > 1e-3
# patching after the last layer at those positions changes nothing at later positions' earlier layers
pl = C.run_lm(m, ids_c, mask_c, collect_pos=pos, patch=(len(m.transformer.h), epos, vals[-1]), logits_pos=pos[:, 1])
assert (pl["hs"] - cl["hs"]).abs().max().item() < 1e-5
print("ALL OK")
