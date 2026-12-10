"""[planning_causal] Which hidden states form the prefix representation H.

layer_source (VQ-VAE config key):
  None  -> the authors' choice: Lmodel.hidden_states(...)[:, :-2] (blocks 1..L-1), then skip_every_layer
  "emb" -> token embeddings only (no attention, no MLP): tests whether H needs any computation
  [i, ...] -> these indices of Lmodel.hidden_states(...) (index 0 = after block 1)
"""
import torch


def prefix_layers(Lmodel, prompt_ids, full_hidden_states, layer_source, T=None):
    T = T if T is not None else prompt_ids.size(1)
    if layer_source is None:
        return full_hidden_states[:, :-2, :T, :]
    if layer_source == "emb":
        return Lmodel.transformer.wte(prompt_ids[:, :T])[:, None]
    return full_hidden_states[:, list(layer_source), :T, :]
