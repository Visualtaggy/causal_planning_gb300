"""
[planning_causal] Interventional tests of branch awareness on trained PF-Long models.

No training of the language model; uses runs/<exp>/LLMout/ckpt.pt only.

What it does, per model:
  1. Fresh test graphs (same generator/config as the run's data, new seed).
  2. Clean pass: greedy decoding -> which correct path the model chooses; keep correctly solved samples
     (as the paper's MI analysis does).
  3. Linear probes, per layer (0 = token embeddings, 1..L = after each block) at three positions:
        colon  - the last prompt token ':'      (end of the paper's "prefix")
        start  - the generated start token '1' (the step that predicts t1: decision point)
        t1     - the chosen path's t1 token     (the model is now committed to one path)
     Targets: the node label at t1..t4 of the alternative path (alt), chosen path, start decoy (sd),
     goal decoy (gd, goal-decoy data only), and a random off-path node (clutter).
     Reported as test accuracy and as information in bits (H(label) - test cross-entropy).
  4. Input interventions that keep every token position fixed: one edge of a path is replaced by
     an edge between two labels that do not occur in the graph.
        alt_mid   cut the alternative path between t2 and t3 (no longer a valid plan; t4 still goal-adjacent)
        alt_goal  cut the alternative path's t4-goal edge     (still start-connected; t4 no longer goal-adjacent)
        alt_start cut the alternative path's start-t1 edge    (t4 still goal-adjacent)
        sd_mid    cut the start decoy between t2 and t3       (control)
        gd_goal   cut the goal decoy's t4-goal edge           (goal-decoy data)
        gd_mid    cut the goal decoy between t2 and t3        (goal-decoy data)
     For each: behaviour (does the model still produce its chosen path; first-step probabilities)
     and the information about each target, with the clean probes ("transfer") and with probes
     refit on intervened data ("refit").
       H_branch predicts: alt_mid / alt_start remove information about the alternative path's t4.
       H_goal   predicts: alt t4 information survives alt_mid / alt_start and disappears with alt_goal;
                          gd t4 behaves like alt t4.
  5. Activation patching: for alt_goal, alt_mid and gd_goal, the intervened run's residual stream is
     patched into the clean run at the edited edge's two token positions, at one layer at a time.
     Read-out: alt t4 (or gd t4) information at the colon/start positions and P(alt t1).
     Shows at which depth the model reads the edited edge.

Usage:
  python causal_tests.py --run runs/long_orig_ntp_s11_full16m
  python causal_tests.py --run runs/long_goaldecoy_ntp_s11_full16m --n 40000
Output: <run>/causal_results.json and <run>/causal_summary.txt
"""
import argparse, json, math, os, pathlib, random, subprocess, sys, time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from model import GPT, GPTConfig  # noqa: E402

POSITIONS = ("colon", "start", "t1")


# ----------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------
def make_data(variant, max_nodes, n, seed, data_root, workers):
    d = pathlib.Path(data_root) / f"causal_long_{variant}_{max_nodes}_s{seed}"
    samples = d / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    jl = samples / "causal.jsonl"
    have = sum(1 for _ in open(jl, "rb")) if jl.exists() else 0
    if have >= n:
        return jl
    tmpl = json.load(open(ROOT / "data/path_finding/PF_long1decoy_easier_config.json"))
    cfg = dict(tmpl, max_nodes=max_nodes, n_goal_decoy=(1 if variant == "goaldecoy" else 0),
               output_dir=str(samples), visualize=False, dataset_name="causal", seed=seed, dataset_size=n)
    cp = d / "config.json"
    json.dump(cfg, open(cp, "w"), indent=2)
    cmd = [sys.executable, str(ROOT / "data/path_finding/path_finding_generate_multi_cpu.py"), "--config", str(cp),
           "--skip-block-analysis", "--no-visualize", "--num-workers", str(workers or max(1, (os.cpu_count() or 2) - 1))]
    print("== generating test graphs:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)
    return jl


class Tok:
    def __init__(self, max_nodes):
        self.mn = max_nodes
        self.comma, self.colon = max_nodes + 2, max_nodes + 3

    def prompt(self, edges):
        ids = []
        for i, e in enumerate(edges):
            a, b = e.split("-")
            ids += [int(a), int(b), self.colon if i == len(edges) - 1 else self.comma]
        return ids


def path_edge(path, k):
    """k-th edge of a path given as a list of labels (str)."""
    return path[k], path[k + 1]


def edge_index(edges, a, b):
    for i, e in enumerate(edges):
        x, y = e.split("-")
        if (x, y) == (a, b) or (x, y) == (b, a):
            return i
    return -1


def clutter_node(sample, rng):
    on = set()
    for p in sample["correct_paths"] + sample.get("decoy_paths", []) + sample.get("goal_decoy_paths", []):
        on.update(p)
    nodes = set()
    for e in sample["edges"]:
        nodes.update(e.split("-"))
    cl = sorted(n for n in nodes if n not in on)
    return int(rng.choice(cl)) if cl else -1


# which edge of which path each intervention cuts. Paths: correct/sd = [1,t1,t2,t3,t4,X];
# goal decoy = [X,g1,g2,g3,g4,2] (g4 is the goal's neighbour, as in the MI scripts)
INTERVENTIONS = {
    "alt_mid": ("alt", 2), "alt_goal": ("alt", 4), "alt_start": ("alt", 0),
    "sd_mid": ("sd", 2), "gd_goal": ("gd", 4), "gd_mid": ("gd", 2),
}


# ----------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------
def load_lm(run, device):
    ck = list((run / "LLMout").rglob("ckpt.pt"))
    ck = [c for c in ck if "mtl_" not in str(c)] or ck
    if not ck:
        sys.exit(f"no LLMout/ckpt.pt in {run}")
    c = torch.load(ck[0], map_location="cpu", weights_only=False)
    m = GPT(GPTConfig(**c["model_args"]))
    sd = {k.replace("_orig_mod.", ""): v for k, v in c["model"].items()}
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval()


@torch.no_grad()
def run_lm(m, ids, mask, collect_pos=None, patch=None, logits_pos=None):
    """Forward pass with optional residual patching.
    collect_pos: (B, P) positions -> returns hs (B, P, L+1, D) [layer 0 = embeddings]
    patch: (layer, pos (B,2), values (B,2,D)) -> overwrite residual after `layer` at pos
    logits_pos: (B,) -> returns log-probs (B, V) at that position (and all positions if None)"""
    x = m.transformer.drop(m.transformer.wte(ids))
    B = ids.size(0)
    ar = torch.arange(B, device=ids.device)
    hs = []

    def maybe_patch(x, layer):
        if patch is not None and patch[0] == layer:
            x = x.clone()
            for j in range(patch[1].size(1)):
                x[ar, patch[1][:, j]] = patch[2][:, j].to(x.dtype)
        return x

    x = maybe_patch(x, 0)
    if collect_pos is not None:
        hs.append(torch.stack([x[ar, collect_pos[:, j]] for j in range(collect_pos.size(1))], 1))
    for li, blk in enumerate(m.transformer.h, start=1):
        x = blk(x, attention_mask=mask)
        x = maybe_patch(x, li)
        if collect_pos is not None:
            hs.append(torch.stack([x[ar, collect_pos[:, j]] for j in range(collect_pos.size(1))], 1))
    out = {}
    if collect_pos is not None:
        out["hs"] = torch.stack(hs, 2)  # (B, P, L+1, D)
    if logits_pos is not None:
        h = m.transformer.ln_f(x[ar, logits_pos])
        out["logp"] = F.log_softmax(m.lm_head(h).float(), -1)
    out["x_all"] = x
    return out


@torch.no_grad()
def residual_at(m, ids, mask, layer_pos):
    """Residual stream at all layers for given positions (B, K) -> (L+1, B, K, D)."""
    x = m.transformer.drop(m.transformer.wte(ids))
    B = ids.size(0)
    ar = torch.arange(B, device=ids.device)
    res = [torch.stack([x[ar, layer_pos[:, j]] for j in range(layer_pos.size(1))], 1)]
    for blk in m.transformer.h:
        x = blk(x, attention_mask=mask)
        res.append(torch.stack([x[ar, layer_pos[:, j]] for j in range(layer_pos.size(1))], 1))
    return torch.stack(res, 0)


@torch.no_grad()
def greedy(m, ids, mask, steps=6):
    for _ in range(steps):
        x = m.transformer.drop(m.transformer.wte(ids))
        for blk in m.transformer.h:
            x = blk(x, attention_mask=mask)
        nxt = m.lm_head(m.transformer.ln_f(x[:, -1])).argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], 1)
        mask = torch.cat([mask, torch.ones_like(nxt)], 1)
    return ids


def batchify(prompts, suffix=None, device="cpu"):
    """Left-pad prompts (lists of ids) to a common length; append suffix tokens (lists, same length)."""
    L = max(len(p) for p in prompts)
    ids, mask, off = [], [], []
    for i, p in enumerate(prompts):
        pad = L - len(p)
        s = suffix[i] if suffix is not None else []
        ids.append([0] * pad + p + s)
        mask.append([0] * pad + [1] * (len(p) + len(s)))
        off.append(pad)
    return (torch.tensor(ids, device=device), torch.tensor(mask, device=device), torch.tensor(off, device=device), L)


# ----------------------------------------------------------------------------------------------
# probes
# ----------------------------------------------------------------------------------------------
@torch.autocast("cuda", enabled=False)
def fit_probe(Xtr, Ytr, Xva, Yva, n_cls, device, wds=(1e-3, 1e-2, 1e-1), steps=200):
    """Multinomial logistic regression for several targets at once.
    X: (N, D) float; Y: (N, T) long, -1 = missing. Returns per-target (W, b) chosen by val CE."""
    mu, sdv = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-5
    Xtr, Xva = (Xtr - mu) / sdv, (Xva - mu) / sdv
    T, D = Ytr.size(1), Xtr.size(1)
    best = [None] * T
    best_ce = [float("inf")] * T
    for wd in wds:
        W = torch.zeros(T, D, n_cls, device=device, requires_grad=True)
        b = torch.zeros(T, n_cls, device=device, requires_grad=True)
        opt = torch.optim.Adam([W, b], lr=0.01)
        for _ in range(steps):
            opt.zero_grad()
            logits = torch.einsum("nd,tdc->ntc", Xtr, W) + b
            m = Ytr >= 0
            loss = F.cross_entropy(logits[m], Ytr[m]) + wd * (W ** 2).sum() / T
            loss.backward()
            opt.step()
        with torch.no_grad():
            lv = torch.einsum("nd,tdc->ntc", Xva, W) + b
            for t in range(T):
                mt = Yva[:, t] >= 0
                if mt.sum() == 0:
                    continue
                ce = F.cross_entropy(lv[mt, t], Yva[mt, t]).item()
                if ce < best_ce[t]:
                    best_ce[t] = ce
                    best[t] = (W[t].detach().clone(), b[t].detach().clone())
    return dict(mu=mu, sd=sdv, params=best)


@torch.autocast("cuda", enabled=False)
@torch.no_grad()
def eval_probe(P, X, Y, prior_logp):
    """Returns per-target dict(acc, bits) on (X, Y). bits = H(Y) - CE, using the train prior for H."""
    X = (X - P["mu"]) / P["sd"]
    out = []
    for t, prm in enumerate(P["params"]):
        mt = Y[:, t] >= 0
        if prm is None or mt.sum() < 20:
            out.append(None)
            continue
        lg = X[mt] @ prm[0] + prm[1]
        y = Y[mt, t]
        ce = F.cross_entropy(lg, y).item() / math.log(2)
        h = -(prior_logp[t][y]).mean().item() / math.log(2)
        out.append(dict(acc=round((lg.argmax(-1) == y).float().mean().item(), 4), bits=round(h - ce, 4),
                        n=int(mt.sum())))
    return out


def label_prior(Y, n_cls):
    pri = []
    for t in range(Y.size(1)):
        y = Y[:, t][Y[:, t] >= 0]
        c = torch.bincount(y, minlength=n_cls).float() + 1.0
        pri.append(torch.log(c / c.sum()))
    return pri


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=40000, help="test graphs to generate (about half are solved)")
    ap.add_argument("--seed", type=int, default=777, help="graph seed (differs from the train/vqvae/mi splits)")
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--keep_incorrect", action="store_true", help="smoke testing only")
    ap.add_argument("--patch_n", type=int, default=4000, help="test samples used for patching sweeps")
    ap.add_argument("--probe_steps", type=int, default=200)
    ap.add_argument("--force", action="store_true", help="redo even if causal_results.json exists")
    ap.add_argument("--data_only", action="store_true", help="only generate the test graphs")
    ap.add_argument("--probe_wds", default="1e-3,1e-2,1e-1")
    a = ap.parse_args()
    t0 = time.time()
    WDS = tuple(float(x) for x in a.probe_wds.split(","))
    run = pathlib.Path(a.run)
    run = run if run.is_absolute() else ROOT / run
    if (run / "causal_results.json").exists() and not a.force:
        print(f"== {run.name}: causal_results.json exists, skipping (use --force to redo)")
        return
    meta = json.load(open(run / "experiment.json"))
    variant, mn = meta["args"]["variant"], meta["max_nodes"]
    if meta["args"]["task"] != "long":
        sys.exit("causal_tests.py is written for PF-Long")
    dev = a.device
    data_root = a.data_root or os.environ.get("PC_DATA") or str(ROOT / "runs")
    jl = make_data(variant, mn, a.n, a.seed, data_root, a.workers)
    if a.data_only:
        return
    samples = [json.loads(l) for l in open(jl, "rb")][: a.n]
    print(f"== {run.name}: {len(samples)} graphs, variant={variant}, max_nodes={mn}", flush=True)
    tok = Tok(mn)
    m = load_lm(run, dev)
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    n_cls = mn + 1
    has_gd = variant == "goaldecoy"

    # ---------------- clean pass: generation ----------------
    chosen, ok = [], []
    for i in range(0, len(samples), a.batch):
        S = samples[i:i + a.batch]
        ids, mask, _, L = batchify([tok.prompt(s["edges"]) for s in S], device=dev)
        out = greedy(m, ids, mask)[:, L:].tolist()
        for s, o in zip(S, out):
            # o = [1, t1, t2, t3, t4, 2]; compare t1..t4 like the MI scripts
            c = [list(map(int, p[1:5])) for p in s["correct_paths"]]
            k = c.index(o[1:5]) if o[1:5] in c else -1
            chosen.append(k)
            ok.append(k >= 0)
    acc = float(np.mean(ok))
    print(f"   accuracy {acc:.3f}", flush=True)
    keep = [i for i in range(len(samples)) if ok[i] or a.keep_incorrect]
    if a.keep_incorrect:
        chosen = [k if k >= 0 else 0 for k in chosen]
    if len(keep) < 200:
        sys.exit(f"only {len(keep)} solved samples - model too weak for this analysis")
    rng = np.random.default_rng(0)
    rng.shuffle(keep)

    # roles per sample: path label lists
    def roles(s, k):
        r = dict(chosen=s["correct_paths"][k], alt=s["correct_paths"][1 - k], sd=s["decoy_paths"][0])
        if has_gd and s.get("goal_decoy_paths"):
            r["gd"] = s["goal_decoy_paths"][0]
        return r

    targets = [f"{p}_t{t}" for p in ("alt", "chosen", "sd") + (("gd",) if has_gd else ()) for t in (1, 2, 3, 4)] + ["clutter"]

    def labels(s, k, idx):
        r = roles(s, k)
        y = []
        for tname in targets:
            if tname == "clutter":
                y.append(clutter_node(s, random.Random(idx)))
                continue
            p, t = tname.split("_t")
            y.append(int(r[p][int(t)]) if p in r else -1)
        return y

    Y = torch.tensor([labels(samples[i], chosen[i], i) for i in keep], device=dev)

    # ---------------- feature extraction ----------------
    def features(edge_lists, ks, batch_idx):
        """Teacher-forced on [prompt][1, chosen t1] ; returns (N, P, L+1, D) float16 on CPU and logp at 'start'."""
        H, LP = [], []
        for i in range(0, len(edge_lists), a.batch):
            E = edge_lists[i:i + a.batch]
            pr = [tok.prompt(e) for e in E]
            suf = [[1, int(roles(samples[j], k)["chosen"][1])] for j, k in zip(batch_idx[i:i + a.batch], ks[i:i + a.batch])]
            ids, mask, off, L = batchify(pr, suf, device=dev)
            pos = torch.tensor([[L - 1, L, L + 1]] * len(E), device=dev)
            o = run_lm(m, ids, mask, collect_pos=pos, logits_pos=pos[:, 1])
            H.append(o["hs"].float().cpu().half())
            LP.append(o["logp"].cpu())
        return torch.cat(H), torch.cat(LP)

    edges_clean = [samples[i]["edges"] for i in keep]
    ks = [chosen[i] for i in keep]
    Hc, LPc = features(edges_clean, ks, keep)
    N = len(keep)
    ntr, nva = int(0.6 * N), int(0.15 * N)
    tr, va, te = slice(0, ntr), slice(ntr, ntr + nva), slice(ntr + nva, N)
    prior = label_prior(Y[tr], n_cls)
    n_layers = Hc.size(2)
    print(f"   {N} solved samples; features {tuple(Hc.shape)}; fitting probes", flush=True)

    probes, clean = {}, {}
    for pi, pn in enumerate(POSITIONS):
        for l in range(n_layers):
            X = Hc[:, pi, l].to(dev).float()
            P = fit_probe(X[tr], Y[tr], X[va], Y[va], n_cls, dev, WDS, a.probe_steps)
            probes[(pn, l)] = P
            clean[f"{pn}|{l}"] = dict(zip(targets, eval_probe(P, X[te], Y[te], prior)))
    print(f"   probes done ({time.time() - t0:.0f}s)", flush=True)

    def info(res, pn, tname):
        return {int(k.split("|")[1]): (v[tname]["bits"] if v.get(tname) else None)
                for k, v in res.items() if k.startswith(pn + "|")}

    # first-step probabilities (start position predicts t1)
    def step_probs(LP, idxs, kk):
        out = {}
        for role in ("chosen", "alt", "sd") + (("gd",) if has_gd else ()):
            v = []
            for row, (j, k) in enumerate(zip(idxs, kk)):
                r = roles(samples[j], k)
                if role in r:
                    lab = int(r[role][1]) if role != "gd" else int(r[role][-2])  # gd: label of its goal-side node
                    v.append(LP[row, lab].exp().item())
            out[f"p_{role}_t1" if role != "gd" else "p_gd_t4label"] = round(float(np.mean(v)), 4) if v else None
        return out

    result = dict(run=run.name, variant=variant, max_nodes=mn, n_graphs=len(samples), accuracy=round(acc, 4),
                  n_solved=N, split=dict(train=ntr, val=nva, test=N - ntr - nva), targets=targets,
                  layers="0 = token embeddings, l = after block l", positions=list(POSITIONS),
                  clean_probes=clean, clean_step_probs=step_probs(LPc[te], [keep[i] for i in range(ntr + nva, N)], ks[ntr + nva:]),
                  interventions={}, patching={})

    # ---------------- interventions ----------------
    def intervene(s, k, name, idx):
        role, ek = INTERVENTIONS[name]
        r = roles(s, k)
        if role not in r:
            return None
        a_, b_ = path_edge(r[role], ek)
        ei = edge_index(s["edges"], a_, b_)
        if ei < 0:
            return None
        used = set()
        for e in s["edges"]:
            used.update(e.split("-"))
        free = [str(x) for x in range(3, mn + 1) if str(x) not in used]
        if len(free) < 2:
            return None
        u = random.Random(idx * 7 + 3).sample(free, 2)
        E = list(s["edges"])
        E[ei] = f"{u[0]}-{u[1]}"
        return E, ei

    names = [n for n in INTERVENTIONS if has_gd or not n.startswith("gd")]
    for name in names:
        rows = [(j, intervene(samples[keep[j]], ks[j], name, keep[j])) for j in range(N)]
        rows = [(j, x) for j, x in rows if x is not None]
        if len(rows) < 200:
            continue
        J = [j for j, _ in rows]
        E2 = [x[0] for _, x in rows]
        # behaviour: greedy generation on the intervened graph
        beh = dict(chosen=0, alt=0, other=0)
        for i in range(0, len(J), a.batch):
            ids, mask, _, L = batchify([tok.prompt(e) for e in E2[i:i + a.batch]], device=dev)
            out = greedy(m, ids, mask)[:, L:].tolist()
            for j, o in zip(J[i:i + a.batch], out):
                r = roles(samples[keep[j]], ks[j])
                if o[1:5] == list(map(int, r["chosen"][1:5])):
                    beh["chosen"] += 1
                elif o[1:5] == list(map(int, r["alt"][1:5])):
                    beh["alt"] += 1
                else:
                    beh["other"] += 1
        beh = {k: round(v / len(J), 4) for k, v in beh.items()}
        Hi, LPi = features(E2, [ks[j] for j in J], [keep[j] for j in J])
        Ji = torch.tensor(J)
        in_te = Ji >= ntr + nva
        in_tr = Ji < ntr
        in_va = (~in_te) & (~in_tr)
        Yi = Y[Ji.to(dev)]
        transfer, refit = {}, {}
        for pi, pn in enumerate(POSITIONS):
            for l in range(n_layers):
                X = Hi[:, pi, l].to(dev).float()
                transfer[f"{pn}|{l}"] = dict(zip(targets, eval_probe(probes[(pn, l)], X[in_te.to(dev)], Yi[in_te.to(dev)], prior)))
                P = fit_probe(X[in_tr.to(dev)], Yi[in_tr.to(dev)], X[in_va.to(dev)], Yi[in_va.to(dev)], n_cls, dev, WDS, a.probe_steps)
                refit[f"{pn}|{l}"] = dict(zip(targets, eval_probe(P, X[in_te.to(dev)], Yi[in_te.to(dev)], prior)))
        sp = step_probs(LPi[in_te], [keep[j] for j in J if j >= ntr + nva], [ks[j] for j in J if j >= ntr + nva])
        result["interventions"][name] = dict(n=len(J), behaviour=beh, step_probs=sp, transfer=transfer, refit=refit)
        print(f"   {name}: n={len(J)} behaviour={beh} step={sp} ({time.time() - t0:.0f}s)", flush=True)

        # ---------------- activation patching sweep ----------------
        if name in ("alt_goal", "alt_mid", "gd_goal"):
            tgt = "gd_t4" if name.startswith("gd") else "alt_t4"
            ti = targets.index(tgt)
            sel = [q for q, j in enumerate(J) if j >= ntr + nva][: a.patch_n]
            acc_h = {l: {pn: [] for pn in ("colon", "start")} for l in range(n_layers)}
            acc_p = {l: [] for l in range(n_layers)}
            for i in range(0, len(sel), a.batch):
                qs = sel[i:i + a.batch]
                jj = [J[q] for q in qs]
                pr_c = [tok.prompt(samples[keep[j]]["edges"]) for j in jj]
                pr_i = [tok.prompt(E2[q]) for q in qs]
                suf = [[1, int(roles(samples[keep[j]], ks[j])["chosen"][1])] for j in jj]
                ids_c, mask_c, off, L = batchify(pr_c, suf, device=dev)
                ids_i, mask_i, _, _ = batchify(pr_i, suf, device=dev)
                ei = torch.tensor([rows[q][1][1] for q in qs], device=dev)
                epos = torch.stack([off + 3 * ei, off + 3 * ei + 1], 1)
                vals_all = residual_at(m, ids_i, mask_i, epos)  # (L+1, B, 2, D)
                pos = torch.tensor([[L - 1, L, L + 1]] * len(qs), device=dev)
                alt_lab = torch.tensor([int(roles(samples[keep[j]], ks[j])["alt"][1]) for j in jj], device=dev)
                for l in range(n_layers):
                    o = run_lm(m, ids_c, mask_c, collect_pos=pos, patch=(l, epos, vals_all[l]), logits_pos=pos[:, 1])
                    for pi, pn in enumerate(("colon", "start")):
                        acc_h[l][pn].append(o["hs"][:, pi].float().cpu())
                    acc_p[l].append(o["logp"].gather(1, alt_lab[:, None]).exp().squeeze(1).cpu())
            Ysel = Y[torch.tensor([J[q] for q in sel], device=dev)]
            curve = {}
            for l in range(n_layers):
                entry = {"p_alt_t1": round(torch.cat(acc_p[l]).mean().item(), 4)}
                for pn in ("colon", "start"):
                    hsel = torch.cat(acc_h[l][pn]).to(dev)  # (n, L+1, D)
                    # read out with the clean probe at the layer where the target is best decoded (clean)
                    best_l = max(range(n_layers), key=lambda ll: (clean[f"{pn}|{ll}"][tgt] or {}).get("bits", -9))
                    r_ = eval_probe(probes[(pn, best_l)], hsel[:, best_l], Ysel, prior)[ti]
                    entry[f"{pn}_bits_{tgt}@L{best_l}"] = r_["bits"] if r_ else None
                curve[l] = entry
            result["patching"][name] = curve
            print(f"   patching {name} done ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- summary ----------------
    lines = [f"{run.name}: accuracy {acc:.3f}, {N} solved samples ({time.time() - t0:.0f}s)",
             "information (bits) about each target, clean probes, best layer per target:"]
    for pn in POSITIONS:
        row = []
        for tname in targets:
            v = info(clean, pn, tname)
            v = {k: x for k, x in v.items() if x is not None}
            if v:
                bl = max(v, key=v.get)
                row.append(f"{tname}={v[bl]:.2f}(L{bl})")
        lines.append(f"  {pn:6s} " + " ".join(row))
    for name, d in result["interventions"].items():
        lines.append(f"{name}: behaviour {d['behaviour']}; step probs {d['step_probs']}")
        for pn in ("colon", "start"):
            row = []
            for tname in ("alt_t1", "alt_t4", "chosen_t4", "sd_t4") + (("gd_t4",) if has_gd else ()):
                c = {k: x for k, x in info(clean, pn, tname).items() if x is not None}
                if not c:
                    continue
                bl = max(c, key=c.get)
                tr_ = (d["transfer"][f"{pn}|{bl}"].get(tname) or {}).get("bits")
                rf = (d["refit"][f"{pn}|{bl}"].get(tname) or {}).get("bits")
                row.append(f"{tname} {c[bl]:.2f}->{tr_}/{rf}")
            lines.append(f"    {pn:6s} clean->transfer/refit: " + "; ".join(row))
    for name, curve in result["patching"].items():
        lines.append(f"patching {name} (layer: readouts): " +
                     " | ".join(f"{l}:" + ",".join(f"{v}" for v in e.values()) for l, e in curve.items()))
    txt = "\n".join(lines)
    print(txt, flush=True)
    json.dump(result, open(run / "causal_results.json", "w"), indent=1)
    (run / "causal_summary.txt").write_text(txt + "\n")
    print(f"== wrote {run / 'causal_results.json'}", flush=True)
    try:
        from run_xdist import notify
        am = result["interventions"].get("alt_mid", {})
        msg = f"causal {run.name} DONE ({(time.time()-t0)/60:.0f} min), acc {acc:.3f}"
        if am:
            msg += f"; alt_mid keeps chosen path {am['behaviour']['chosen']:.2f}"
        notify(msg)
    except Exception as e:  # notification is optional
        print("notify failed:", e)


if __name__ == "__main__":
    if torch.cuda.is_available():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            main()
    else:
        main()
