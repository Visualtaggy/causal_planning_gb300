"""Oracle test for the reconstructed evaluate_path_accuracy."""
import sys, torch
sys.path.insert(0, sys.argv[1])
from torch.utils.data import DataLoader, Subset
from path_finding_llm_utilities import PathFindingDataset, custom_collate_fn
from path_finding_llm_evaluation import evaluate_path_accuracy

ds = PathFindingDataset(sys.argv[2], max_seq_length=128, max_nodes=int(sys.argv[3]), number_of_hyphens=0)
sub = Subset(ds, range(200))
dl = DataLoader(sub, batch_size=32, collate_fn=custom_collate_fn)

class Cfg: block_size = 128
class Oracle(torch.nn.Module):
    """Emits a fixed target path (chosen by `pick`) token by token, keyed on the prompt."""
    def __init__(self, pick):
        super().__init__(); self.config = Cfg(); self.table = {}; self.pick = pick
        self.V = ds.vocab_size
        for i in range(200):
            it = ds[i]; key = tuple(it["prompt_ids"][it["prompt_attention_mask"].bool()].tolist())
            self.table[key] = pick(it)
    def forward(self, idx, attention_mask=None):
        B, T = idx.shape
        logits = torch.zeros(B, T, self.V)
        for b in range(B):
            toks = idx[b][attention_mask[b].bool()].tolist() if attention_mask is not None else idx[b].tolist()
            # find the prompt prefix (up to and including ':')
            colon = toks.index(ds.vocab[":"])
            key, gen = tuple(toks[:colon+1]), toks[colon+1:]
            target = self.table[key]
            nxt = target[len(gen)] if len(gen) < len(target) else 3  # non-goal filler once target exhausted
            logits[b, -1, nxt] = 10.0
        return logits, None

r = evaluate_path_accuracy(Oracle(lambda it: it["correct_path_ids"][1]), dl, "cpu", max_new_tokens=12)
print("oracle (2nd correct path):", r["accuracy"], r["results"][0]["generated_tokens"], r["results"][0]["correct_tokens"])
assert r["accuracy"] == 1.0
r = evaluate_path_accuracy(Oracle(lambda it: it["decoy_path_ids"][0][:-1] + [2]), dl, "cpu", max_new_tokens=12)
print("decoy-following model:", r["accuracy"]); assert r["accuracy"] == 0.0
r = evaluate_path_accuracy(Oracle(lambda it: it["correct_path_ids"][0][:-1]), dl, "cpu", max_new_tokens=12)
print("truncated path (no goal):", r["accuracy"]); assert r["accuracy"] == 0.0
print("PASS")
