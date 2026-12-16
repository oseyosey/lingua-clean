"""Configs for w1152 on the decontaminated DCLM-Baseline-1.0 stream (setup/prepare_dclm_baseline_decon.py): validation
of the new data, and the base recipe of the safety-pretraining study.

Same recipe as multisample_dc_w1152/fresh_* (setup/make_multisample_dc_configs.py: data_constrainedv2 config(),
LR 2.1e-3, bs256 x 4096, WSD 1-sqrt over the last 10%, warmup 1 token per body + head param, matrix-only weight decay,
32 GPUs = 8 GB300 nodes), on unique data from assets/data/dclm_baseline_decontaminated/stream_50b.

    dclm_4c        main run to 4x Chinchilla (C = 20 x (body + head) = 8.59B tokens, as 4 x 2,049 steps;
                   32,784 steps, 34.4B tokens: the step counts of multisample_dc_w1152/fresh_*)
    dclm_1c/_2c    decay branches from dclm_4c's checkpoints at 1C / 2C - 10%
    smoke          100 steps on 8 GPUs (bs64, the same 8 sequences per GPU), eval at the end on a short OLMES list

Evals: OLMES DOWNSTREAM (avg7 + BPB tasks, as multisample_dc_w1152), token-stream validation on this corpus's
held-out set (10,000 docs disjoint from every stream) and Paloma (packed). Nothing derived from scottgeng00/dclm-8m
(dclm_dolmino_subsets, dclm_qwen3_tokens*, its dclm_heldout) is used for training or validation.
Launched by scripts/dataconstrained_orchestrate.py --group dclm_decon_w1152 (branches wait for their checkpoint).

    .venv-kd/bin/python setup/make_dclm_decon_configs.py
    .venv-kd/bin/python setup/make_dclm_decon_configs.py --sweep 1152   # -> dclm_decon_w1152_sweep (SWEEPS below)
    .venv-kd/bin/python setup/make_dclm_decon_configs.py --sweep 1536   # -> dclm_decon_w1536_sweep

--sweep WIDTH: the same 4C main run + 1C / 2C decay branches for each (batch size, LR) in SWEEPS[WIDTH], as a sanity
check of the recipe (for w1152, bs256 at 2.1e-3 is dclm_4c itself and is not repeated). C = 20 x (body + head) of
that width. Names bs{B}_lr{LR}_{4c,1c,2c}; warmup stays 1 token
per body + head param, so it scales in steps with the batch size; steps per C double at bs128 (on 16 GPUs, the same
8 sequences per GPU). Evaluated on the decon held-out loss and Paloma BPB only (no OLMES).
"""
import argparse
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "setup"))
import make_dataconstrained_configs as dc  # noqa: E402
from scripts.launch_olmes_suite import DOWNSTREAM  # noqa: E402

GROUP = "dclm_decon_w1152"
OUT = f"{ROOT}/apps/main/configs/experiments/{GROUP}"
DATA = "/home/sgeng/scottg/pretrain/assets/data/dclm_baseline_decontaminated"
STREAM = f"{DATA}/stream_50b"
HELDOUT = f"{DATA}/heldout"
WIDTH, LR, BS, WD = 1152, 2.1e-3, 256, 0.1
MAIN_MULT, BRANCH_MULTS = 4, (1, 2)
# (batch size, LR) per width. w1536: centers 1.5e-3 at bs256 / 1.05e-3 at bs128 (ladder optima vs width, batch and
# horizon), x1.4 either side.
SWEEPS = {1152: [(256, 1.5e-3), (256, 3e-3), (128, 1.05e-3), (128, 1.5e-3), (128, 2.1e-3)],
          1536: [(256, 1.05e-3), (256, 1.5e-3), (256, 2.1e-3), (128, 7.5e-4), (128, 1.05e-3), (128, 1.5e-3)]}
SMOKE_TASKS = ["arc_easy:rc::olmes:full"]


def finish(cfg, entry, name, tasks=DOWNSTREAM, group=GROUP):
    cfg["name"] = f"{group}-{name}".replace("_", "-")
    cfg["dump_dir"] = "${oc.env:MIDTRAIN_ROOT}/experiments/" + group + "/" + name
    cfg["logging"]["wandb"]["project"] = f"lingua-clean-{group}"
    val = cfg["eval"]["validation"]
    # Validation on this corpus only: the held-out docs of DCLM-baseline-decon + Paloma. dclm_heldout (and anything
    # else built from scottgeng00/dclm-8m: dclm_dolmino_subsets, dclm_qwen3_tokens*) is deliberately not used.
    val["token_streams"] = [HELDOUT] + [t for t in val["token_streams"] if "dclm_qwen3_tokens" not in t]
    assert not any(b in t for t in val["token_streams"] for b in ("dclm_qwen3_tokens", "dclm_subsets", "dolmino", "dclm_8m"))
    val["token_stream_rolling_batch_tokens"] = 8192
    cfg["eval"]["olmes"].update(tasks=tasks, model_type="vllm", timeout_hours=7.0)
    entry.update(name=name, qos="high")
    return name, cfg, entry


def runs(lr=LR, bs=BS, group=GROUP, prefix="dclm", smoke=True, tasks=DOWNSTREAM, width=WIDTH):
    s = dc.shape(width)
    tps = bs * dc.SEQ
    n_tokens = json.load(open(f"{STREAM}/meta.json"))["tokens"] - 1
    kw = dict(warmup_params=s["body"] + s["embedding"], stream=STREAM, group=dc.GROUP_V2)
    main = f"{prefix}_{MAIN_MULT}c"
    main_dir = "${oc.env:MIDTRAIN_ROOT}/experiments/" + group + "/" + main
    # 1C = 4 passes of the multi-sample study's 0.25C pool (2,049 steps), so steps match multisample_dc_w1152/fresh_*.
    per_c = 4 * dc.pool_tokens_v2(width, 0.25) // tps
    main_steps = MAIN_MULT * per_c
    assert main_steps * tps < n_tokens, (main_steps * tps, n_tokens)
    branches = {f"{prefix}_{m}c": m * per_c for m in BRANCH_MULTS}
    cfg, entry = dc.config(width, main, main_steps, lr, bs, WD, 0, "unique", n_tokens,
                           extra_saves={dc.decay_start(e) for e in branches.values()}, **kw)
    entry.update(main=main, mult=MAIN_MULT)
    out = [finish(cfg, entry, main, tasks, group)]
    for name, e in branches.items():
        cfg, entry = dc.config(width, name, e, lr, bs, WD, 0, "unique", n_tokens,
                               branch_from=f"{main_dir}/checkpoints/{dc.decay_start(e):010d}", **kw)
        entry.update(main=main, mult=int(name.rsplit("_", 1)[1][:-1]))
        out.append(finish(cfg, entry, name, tasks, group))
    if not smoke:
        return out
    # Smoke test: same per-GPU load (8 sequences) on 2 nodes, 100 steps, final checkpoint + eval.
    cfg, entry = dc.config(WIDTH, "smoke", 100, LR, BS // 4, WD, 0, "unique", n_tokens, **kw)
    cfg["optim"]["warmup"] = 10
    cfg["checkpoint"]["dump"]["every"] = 100
    out.append(finish(cfg, entry, "smoke", tasks=SMOKE_TASKS))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", type=int, choices=sorted(SWEEPS), help="write the (bs, LR) sweep of this width to "
                    "dclm_decon_w{WIDTH}_sweep")
    a = ap.parse_args()
    sweep_group = f"dclm_decon_w{a.sweep}_sweep"
    out_dir = OUT.replace(GROUP, sweep_group) if a.sweep else OUT
    # The sweep is judged on held-out loss and Paloma BPB only (token-stream validation); no OLMES tasks, so the eval job
    # skips the HF conversion and OLMES (apps/main/eval_olmes.py).
    todo = ([r for bs, lr in SWEEPS[a.sweep]
             for r in runs(lr, bs, sweep_group, f"bs{bs}_lr{dc.lr_fmt(lr)}", smoke=False, tasks=[], width=a.sweep)]
            if a.sweep else runs())
    os.makedirs(out_dir, exist_ok=True)
    manifest = {}
    for name, cfg, entry in todo:
        hdr = (f"# Generated by setup/make_dclm_decon_configs.py ({entry['steps']} steps, {entry['gpus']} GPUs, "
               f"{entry['tokens']:,} tokens).\n")
        with open(f"{out_dir}/{name}.yaml", "w") as f:
            f.write(hdr + yaml.safe_dump(cfg, sort_keys=False))
        manifest[name] = entry
        print(f"{name:22s} steps={entry['steps']:6d} gpus={entry['gpus']:3d} tokens={entry['tokens']:,}"
              + (f" branch_from=...{entry['branch_from'][-30:]}" if "branch_from" in entry else ""))
    json.dump(manifest, open(f"{out_dir}/manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
