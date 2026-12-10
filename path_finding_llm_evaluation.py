"""
Path-finding accuracy evaluation (missing from the authors' release; reconstructed).

A prediction is correct if the greedily generated path (from the first generated
token through the goal token) exactly matches ANY of the sample's correct paths.
"""
import torch
from vqvae_utils import path_finding_generate


@torch.no_grad()
def evaluate_path_accuracy(model, dataloader, device, number_of_hyphens=0,
                           max_new_tokens=10, max_batches=None, max_seq_length=None,
                           goal_token=2, keep_results=64):
    raw = model.module if hasattr(model, "module") else model
    raw = getattr(raw, "_orig_mod", raw)
    was_training = raw.training
    raw.eval()

    correct, total, results = 0, 0, []
    for b_idx, batch in enumerate(dataloader):
        if max_batches is not None and b_idx >= max_batches:
            break
        prompt_ids = batch["prompt_ids"].to(device)
        prompt_mask = batch["prompt_attention_mask"].to(device)
        T0 = prompt_ids.size(1)
        gen, _ = path_finding_generate(raw, prompt_ids, max_new_tokens, temperature=1.0,
                                       top_k=1,  # top_k=1 => greedy
                                       eos_token=goal_token, attention_mask=prompt_mask)
        new = gen[:, T0:].tolist()
        for i, toks in enumerate(new):
            # cut at first goal token (inclusive)
            if goal_token in toks:
                toks = toks[: toks.index(goal_token) + 1]
            options = batch["correct_path_ids"][i]
            ok = any(toks == list(p) for p in options)
            correct += int(ok)
            total += 1
            if len(results) < keep_results:
                results.append({
                    "sample_idx": total - 1,
                    "generated_tokens": [str(t) for t in toks],
                    "correct_tokens": [[str(t) for t in p] for p in options],
                    "is_correct": ok,
                })
    if was_training:
        raw.train()
    return {"accuracy": correct / max(total, 1), "correct_matches": correct,
            "total_samples": total, "results": results}
