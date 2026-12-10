#!/usr/bin/env python3
"""
Generate every config for one experiment from the authors' own templates.

    python make_configs.py --task short --variant goaldecoy --objective ntp --seed 11 --preset colab

Writes runs/<exp>/configs/*.json|.py and prints the exp name. All paths are
relative to the repo root (run every stage from the repo root).

task      : short (PF-Short, paper's "15XL") | long (PF-Long, "long1decoy_easier")
variant   : orig       -> paper's data distribution (start-side decoys only)
            goaldecoy  -> adds goal-side decoys (goal-connected, unreachable from start)
objective : ntp | mtp  (mtp = paper's shared-heads MTL, mtl_length=2, 2 shared blocks)
preset    : smoke  tiny model/data, CPU, minutes (pipeline test only)
            full16m colab, but with the paper's 16M unique training graphs
            colab  paper model size; data/iters sized for one Colab A100 session per stage
            paper  paper's exact settings (16M samples; needs high-RAM + many GPU hours)
"""
import argparse, json, copy, os, pathlib

ROOT = pathlib.Path(__file__).resolve().parent

TASKS = {
    "short": dict(paper_name="15XL", tmpl="PF_15XL/seed11_configs",
                  data_tmpl="data/path_finding/PF_15XL_config.json", n_goal_decoy=2,
                  llm_tmpl="final_config_path_finding_GPT3small_128_longer_train.py"),
    "long": dict(paper_name="long1decoy_easier", tmpl="PF_long1decoy_easier/seed11_configs",
                 data_tmpl="data/path_finding/PF_long1decoy_easier_config.json", n_goal_decoy=1,
                 llm_tmpl="final_config_path_finding_GPT3small_128_longer_train_seed11.py"),
}

# ---- scale presets ---------------------------------------------------------
# PF-Long in the paper: 2000 iters of a ~9537-iter LR schedule (max_iters=2000,
# warmup/decay computed from the full schedule). We reproduce that exactly in
# 'paper' and 'colab' for task=long, and expose it as `truncated_schedule`.
PRESETS = {
    "smoke": dict(
        data=dict(train=60000, val=512, vqvae=2000, mi=1024, trainvocab=200),
        llm=dict(n_layer=4, n_head=4, n_embd=128, batch_size=64, grad_accum=1,
                 max_iters=600, sched_iters=600, eval_interval=200, eval_iters=4,
                 accuracy_eval_samples=128, compile=False, device="cpu", dtype="float32"),
        vq=dict(vqvae1_iters=30, vqvae2_iters=30, path_iters=30, vqvae61_iters=30,
                batch_size=16, device="cpu", dtype="float32", shrink=True),
        mi=dict(batch_size=64, samples=None),
    ),
    "colab": dict(
        data=dict(train=4_000_000, val=32768, vqvae=1_000_000, mi=1_000_000, trainvocab=4000),
        llm=dict(n_layer=12, n_head=12, n_embd=768, batch_size=128, grad_accum=128,
                 max_iters=2000, sched_iters=None, eval_interval=100, eval_iters=64,
                 accuracy_eval_samples=1024, compile=True, device="cuda", dtype=None),
        vq=dict(vqvae1_iters=None, vqvae2_iters=None, path_iters=None, vqvae61_iters=None,
                batch_size=None, device="cuda", dtype=None, shrink=False),
        mi=dict(batch_size=512, samples=500_000),  # 1M -> 500k: ~1.6 h instead of ~3.2 h on an A100
    ),
    "paper": dict(
        data=dict(train=16_000_000, val=32768, vqvae=16_000_000, mi=16_000_000, trainvocab=4000),
        llm=dict(n_layer=12, n_head=12, n_embd=768, batch_size=512, grad_accum=32,
                 max_iters=None, sched_iters=None, eval_interval=None, eval_iters=1024,
                 accuracy_eval_samples=1024, compile=True, device="cuda", dtype=None),
        vq=dict(vqvae1_iters=None, vqvae2_iters=None, path_iters=None, vqvae61_iters=None,
                batch_size=None, device="cuda", dtype=None, shrink=False),
        mi=dict(batch_size=512, samples=None),
    ),
}

# full16m: the colab setup with the paper's 16M unique training graphs (same optimiser steps,
# so each graph is seen ~2x as in the paper instead of ~8x). Needs ~100+ GB RAM to load the data.
PRESETS["full16m"] = copy.deepcopy(PRESETS["colab"])
PRESETS["full16m"]["data"]["train"] = 16_000_000

PAPER_FULL_SCHEDULE_ITERS = int((2.5 * 8 * 1e9) // (512 * 32 * 128) + 1)  # 9537


def exp_name(a):
    return f"{a.task}_{a.variant}_{a.objective}_s{a.seed}_{a.preset}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=TASKS, required=True)
    ap.add_argument("--variant", choices=["orig", "goaldecoy"], default="orig")
    ap.add_argument("--objective", choices=["ntp", "mtp"], default="ntp")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--preset", choices=PRESETS, default="colab")
    ap.add_argument("--max_nodes", type=int, default=None,
                    help="default: 28 (orig, as in paper) / 40 (goaldecoy, so extra trunks don't "
                         "truncate the branching distribution)")
    ap.add_argument("--max_iters", type=int, default=None, help="override LM iterations")
    ap.add_argument("--full_schedule", action="store_true",
                    help="LR schedule ends at max_iters (default for short; long uses the paper's "
                         "truncated 2000-of-9537 schedule unless this flag is set)")
    ap.add_argument("--data_dir", default=None,
                    help="share one dataset across objectives/seeds (default runs/data_<task>_<variant>_<preset>)")
    a = ap.parse_args()

    T, P = TASKS[a.task], PRESETS[a.preset]
    if a.preset == "smoke":  # use a GPU for the smoke test when one is available
        try:
            import torch
            if torch.cuda.is_available():
                P = copy.deepcopy(P)
                P["llm"]["device"] = P["vq"]["device"] = "cuda"
        except ImportError:
            pass
    name = exp_name(a)
    run_dir = pathlib.Path("runs") / name
    cfg_dir = run_dir / "configs"
    (ROOT / cfg_dir).mkdir(parents=True, exist_ok=True)
    data_dir = a.data_dir or f"runs/data_{a.task}_{a.variant}_{a.preset}"
    samples_dir = f"{data_dir}/samples"
    max_nodes = a.max_nodes or (40 if a.variant == "goaldecoy" else 28)

    # ---------------- data configs ----------------
    base = json.load(open(ROOT / T["data_tmpl"]))
    base.update(max_nodes=max_nodes, output_dir=samples_dir, visualize=False,
                n_goal_decoy=(T["n_goal_decoy"] if a.variant == "goaldecoy" else 0))
    seeds = dict(train=42, val=1337, vqvae=61, mi=64, trainvocab=42)  # paper's split seeds
    data_cfgs = []
    for split, n in P["data"].items():
        c = dict(base, dataset_name=split, seed=seeds[split], dataset_size=n)
        p = ROOT / data_dir / "configs" / f"{split}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        json.dump(c, open(p, "w"), indent=2)
        # absolute data dirs (e.g. /workspace/pc_data) are kept absolute
        data_cfgs.append(str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p))

    # ---------------- LM config (.py, exec'd by configurator) ----------------
    L = P["llm"]
    tmpl_dir = ROOT / T["tmpl"]
    if a.task == "long" and not a.full_schedule:
        max_iters = a.max_iters or L["max_iters"] or 2000
        sched = L["sched_iters"] or PAPER_FULL_SCHEDULE_ITERS
    else:
        max_iters = a.max_iters or L["max_iters"] or PAPER_FULL_SCHEDULE_ITERS
        sched = L["sched_iters"] or max_iters
    if a.preset == "smoke":
        sched = max_iters if (a.full_schedule or a.task == "short") else max_iters * 4
    lm_out = f"{run_dir}/LLMout"
    eval_interval = L["eval_interval"] or max(1, max_iters // 50)
    lines = [
        "# generated by make_configs.py from the authors' template " + T["llm_tmpl"],
        "init_from = 'scratch'",
        f"n_layer = {L['n_layer']}", f"n_head = {L['n_head']}", f"n_embd = {L['n_embd']}",
        "padding_avare_RoPE = False",
        f"gradient_accumulation_steps = {L['grad_accum']}",
        f"batch_size = {L['batch_size']}",
        "block_size = 128", "num_hyphens = 0",
        "learning_rate = 6e-4", "decay_lr = True", "min_lr = learning_rate/10",
        f"max_iters = {max_iters}",
        f"warmup_iters = {int(sched * 0.05)}",
        f"lr_decay_iters = {sched}",
        f"save_interval = {max(1, max_iters // 10)}",
        f"eval_interval = {eval_interval}",
        "log_interval = 10",
        f"eval_iters = {L['eval_iters']}",
        f"accuracy_eval_samples = {L['accuracy_eval_samples']}",
        f"base_seed = {a.seed}",
        f"dataset_dir = '{samples_dir}'",
        f"run_name = '{name}'",
        f"out_dir = '{lm_out}'",
        "wandb_log = False",
        f"compile = {L['compile']}",
        f"device = '{L['device']}'",
    ]
    if L["dtype"]:
        lines.append(f"dtype = '{L['dtype']}'")
    if a.objective == "mtp":
        lines += ["multi_token_loss = 'shared_heads'", "mtl_length = 2", "mtl_shared_head_nb_blocks = 2"]
    llm_cfg = cfg_dir / "llm_config.py"
    (ROOT / llm_cfg).write_text("\n".join(lines) + "\n")

    # ---------------- VQ-VAE configs ----------------
    V = P["vq"]
    pre = "mtl_" if a.objective == "mtp" else ""

    def load(fn):
        f = tmpl_dir / fn
        if not f.exists():  # some mtl templates absent -> NTP template (identical apart from paths)
            f = tmpl_dir / fn.replace("mtl_", "")
        return json.load(open(f))

    def common(c, out, iters_key):
        c.update(output_dir=f"{run_dir}/{out}", dataset_dir=samples_dir, max_nodes=max_nodes,
                 base_seed=a.seed, wandb_flag=False, device=V["device"], save_interval=1000,
                 language_model_ckpt_folder_path=lm_out)
        if V["dtype"]:
            c["dtype"] = V["dtype"]
        if V[iters_key]:
            c["max_iters"] = V[iters_key]
            c["lr_decay_iters"] = min(c.get("lr_decay_iters", 1000), V[iters_key])
            c["warmup_iters"] = min(c.get("warmup_iters", 100), max(1, V[iters_key] // 10))
            c["save_interval"] = V[iters_key]
        if V["batch_size"]:
            c["batch_size"] = V["batch_size"]
        return c

    def shrink_tx(tx_cfg):
        tx_cfg["n_head"] = 2  # keep use_flash=True: the non-flash path in modules.py has a mask dtype bug

    written = {}
    if a.task == "short":
        v1 = common(load(f"{pre}vqvae1_config_seed11.json"), "vqvae1_out", "vqvae1_iters")
        v1["vqvae1_config"].update(L=L["n_layer"] - 1, d=L["n_embd"])
        v2 = common(load(f"{pre}vqvae2_config_seed11.json"), "vqvae2_out", "vqvae2_iters")
        v2["first_stage_ckpt_path"] = f"{run_dir}/vqvae1_out"
        if V["shrink"]:
            v1["vqvae1_config"].update(d2=32, num_layers_aggregate_stage=1, codebook_size=32,
                                       usage_tracking_window=50)
            for k in ("config_layerwise_stage", "config_aggregate_stage"):
                shrink_tx(v1["vqvae1_config"][k])
            v2["vqvae2_config"].update(D=64, encoder_num_of_transf_layers=1,
                                       decoder_num_of_transf_layers=1, codebook_size=32,
                                       usage_tracking_window=50)
            for k in ("encoder_config", "decoder_config"):
                shrink_tx(v2["vqvae2_config"][k])
        written["vqvae1"] = v1
        written["vqvae2"] = v2
    else:
        v61 = common(load(f"{pre}vqvae61_config_seed11.json"), "vqvae61_out", "vqvae61_iters")
        v61["vqvae61_config"].update(L=L["n_layer"] - 1, d=L["n_embd"])
        if V["shrink"]:
            v61["skip_every_layer"] = 1
            v61["vqvae61_config"].update(d_aggregate=64, num_layers_aggregate_stage=1,
                                         codebook_size=32, usage_tracking_window=50)
            for k in ("config_layerwise_stage", "config_aggregate_stage"):
                shrink_tx(v61["vqvae61_config"][k])
        written["vqvae61"] = v61
    vp = common(load("vqvae_path_config_seed11.json"), "vqvae_path_out", "path_iters")
    if V["shrink"]:
        vp["vqvae_path_config"].update(d_model=32, num_layers=1, codebook_size=64,
                                       usage_tracking_window=50)
        shrink_tx(vp["vqvae_path_config"]["config_transformer"])
    written["vqvae_path"] = vp
    for k, c in written.items():
        json.dump(c, open(ROOT / cfg_dir / f"{k}.json", "w"), indent=2)

    meta = dict(exp=name, run_dir=str(run_dir), data_dir=data_dir, samples_dir=samples_dir,
                data_configs=data_cfgs, llm_config=str(llm_cfg), max_nodes=max_nodes,
                lm_max_iters=max_iters, lm_schedule_iters=sched, args=vars(a),
                mi_batch_size=P["mi"]["batch_size"], mi_samples=P["mi"].get("samples"))
    json.dump(meta, open(ROOT / run_dir / "experiment.json", "w"), indent=2)
    print(name)


if __name__ == "__main__":
    main()
