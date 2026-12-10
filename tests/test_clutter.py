"""Check clutter nodes: never on any path; near-goal clutter is 2 hops from the goal."""
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from path_finding_llm_utilities import PathFindingDataset
PathFindingDataset.compute_clutter = True
ds = PathFindingDataset(sys.argv[2], max_seq_length=128, max_nodes=int(sys.argv[3]), number_of_hyphens=0)
inv = {v: k for k, v in ds.vocab.items()}
n_r = n_n = 0
for i in range(min(2000, len(ds))):
    s, it = ds.data[i], ds[i]
    on_path = set(x for p in s["correct_paths"] + s.get("decoy_paths", []) + s.get("goal_decoy_paths", []) for x in p)
    adj = {}
    for e in s["edges"]:
        a, b = e.split("-"); adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
    if it["clutter_rand"] >= 0:
        n_r += 1; c = inv[it["clutter_rand"]]
        assert c not in on_path and c in adj
    if it["clutter_neargoal"] >= 0:
        n_n += 1; c = inv[it["clutter_neargoal"]]
        assert c not in on_path and "2" not in adj[c] and (adj[c] & adj["2"])
    assert ds[i]["clutter_rand"] == it["clutter_rand"]  # deterministic
print(f"PASS: clutter valid; present in {n_r/min(2000,len(ds)):.0%} (random) and {n_n/min(2000,len(ds)):.0%} (near-goal) of graphs")
