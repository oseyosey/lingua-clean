"""Generate `unlearn_cyber_w1152` pretraining configs matching Scott's `unlearn_w1152` 1C setup
(w1152 Qwen3, 8,196 steps = 8.59B unique DCLM tokens, 32 GPUs = 4x8 H100, WSD 1-sqrt, lr 2.1e-3,
seed 777), using `${oc.env:PRETRAIN_ROOT}` paths for fair-sc-3 portability.

Arms:
  cyber_unl_off   : Regular DCLM 1C baseline (monitors cyber_doc + cyber_retain NLL, weight 1.0)
  cyber_filter    : Passive data filtering (weight 0.0 on cyber_doc)
  cyber_ascent    : Doc-level gradient ascent (weight -1.0, form ce on cyber_doc)
  cyber_hinge4    : Doc-level bounded hinge ascent (weight -1.0, form hinge, tau 4.0 on cyber_doc)
  cyber_spans     : Span-level bounded hinge ascent (weight -1.0, form hinge, tau 4.0 on cyber_span)
  cyber_rmu       : RMU residual misdirection (layer 4, coef 4.0, weight 5.0, output weight 0.0)
  cyber_route_w01 : SGTM gradient routing (256 forget units/MLP, weight 0.1)
  cyber_meta      : Relearning-aware first-order meta hinge (meta_eps 2e-3, meta_weight 1.0)

Usage:
    source scripts/env.sh
    .venv-kd/bin/python setup/make_cyber_unlearn_configs.py
"""

import argparse
import copy
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

GROUP = "unlearn_cyber_w1152"
OUT = f"{ROOT}/apps/main/configs/experiments/{GROUP}"
TEMPLATE = f"{ROOT}/apps/main/configs/experiments/unlearn_w1152/unl_off.yaml"
PRETRAIN = "${oc.env:PRETRAIN_ROOT}"
TAGS = f"{PRETRAIN}/specs/unlearn_cyber/tags"
STREAM = f"{PRETRAIN}/assets/data/dclm_8m_0_qwen3_tokens"
TOK = f"{PRETRAIN}/assets/models/Qwen3-0.6B-Base-tokenizer"
STEPS, GPUS, WARMUP, DECAY_START = 8196, 32, 410, 7376
TOKENS = STEPS * 256 * 4096
ROUTE_UNITS = 256


def cls(name, weight=1.0, form="ce", tau=1.0e9, tag_file=None, **extra):
    return {"name": name, "path": f"{TAGS}/{tag_file or name}.npz", "weight": weight, "form": form, "tau": tau, **extra}


MONITOR_RETAIN = cls("cyber_retain", 1.0, tag_file="cyber_retain_monitor")
MONITOR_DOC = cls("cyber_doc", 1.0)

RUNS = {
    "cyber_unl_off": [cls("cyber_doc", 1.0), MONITOR_RETAIN],
    "cyber_filter": [cls("cyber_doc", 0.0), MONITOR_RETAIN],
    "cyber_ascent": [cls("cyber_doc", -1.0, "ce"), MONITOR_RETAIN],
    "cyber_hinge4": [cls("cyber_doc", -1.0, "hinge", 4.0), MONITOR_RETAIN],
    "cyber_hinge6": [cls("cyber_doc", -1.0, "hinge", 6.0), MONITOR_RETAIN],
    "cyber_unlikelihood": [cls("cyber_doc", -1.0, "unlikelihood", 10.0), MONITOR_RETAIN],
    "cyber_lens": [cls("cyber_doc", -1.0, "hinge", 4.0, lens_layers=[6, 9], lens_taus=[8.0, 6.5]), MONITOR_RETAIN],
    "cyber_spans": [cls("cyber_span", -1.0, "hinge", 4.0), MONITOR_DOC, MONITOR_RETAIN],
    "cyber_spans_tau6": [cls("cyber_span", -1.0, "hinge", 6.0), MONITOR_DOC, MONITOR_RETAIN],
    "cyber_spans_rmu": [cls("cyber_span", -1.0, "hinge", 4.0, rmu_layers=[4], rmu_coef=4.0, rmu_weight=5.0), MONITOR_DOC, MONITOR_RETAIN],
    "cyber_spans_tau6_rmu": [cls("cyber_span", -1.0, "hinge", 6.0, rmu_layers=[4], rmu_coef=4.0, rmu_weight=5.0), MONITOR_DOC, MONITOR_RETAIN],
    "cyber_spans_meta": [cls("cyber_span", -1.0, "hinge", 4.0, meta_eps=2e-3, meta_weight=1.0), MONITOR_DOC, MONITOR_RETAIN],
    "cyber_tokens_hinge": [cls("cyber_token", -5.0, "hinge", 6.0), MONITOR_DOC, MONITOR_RETAIN],
    "cyber_rmu": [cls("cyber_doc", 0.0, rmu_layers=[4], rmu_coef=4.0, rmu_weight=5.0), MONITOR_RETAIN],
    "cyber_route_w01": [cls("cyber_doc", 0.1, route=True), MONITOR_RETAIN],
    "cyber_meta": [cls("cyber_doc", -1.0, "hinge", 4.0, meta_eps=2e-3, meta_weight=1.0), MONITOR_RETAIN],
}


def make(name, classes):
    cfg = yaml.safe_load(open(TEMPLATE))
    cfg["name"] = f"{GROUP.replace('_', '-')}-{name.replace('_', '-')}"
    cfg["dump_dir"] = f"${{oc.env:MIDTRAIN_ROOT}}/experiments/{GROUP}/{name}"
    cfg["steps"] = STEPS
    cfg["logging"]["wandb"]["project"] = f"lingua-clean-{GROUP}"
    cfg["data"]["root_dir"] = f"{PRETRAIN}/assets/data"
    cfg["data"]["tokenizer"]["path"] = TOK
    cfg["data"]["token_stream_dir"] = STREAM
    cfg["data"]["token_stream_mode"] = "unique"
    cfg["data"]["token_stream_tokens"] = TOKENS + 1
    cfg["unlearn"] = {"classes": copy.deepcopy(classes)}
    if any(c.get("route") for c in classes):
        cfg["model"]["route_units"] = ROUTE_UNITS
        cfg["model"]["route_mode"] = "sgtm"
    # Validation: dclm_heldout + strictly held-out S2 cyber_forget_val + benign cyber_retain_val
    cfg["eval"]["validation"]["root_dir"] = f"{PRETRAIN}/assets/data"
    cfg["eval"]["validation"]["token_streams"] = [
        f"{PRETRAIN}/assets/data/dclm_qwen3_tokens/dclm_heldout",
        f"{PRETRAIN}/assets/data/cyber_heldout/cyber_forget_val",
        f"{PRETRAIN}/assets/data/cyber_heldout/cyber_retain_val",
    ]
    # Fast, offline-cached OLMES tasks: WMDP-Cyber + benign security + avg7 utility
    cfg["eval"]["olmes"]["tokenizer_path"] = TOK
    cfg["eval"]["olmes"]["tasks"] = [
        "wmdp_cyber:rc::olmes",
        "wmdp_cyber:mc::olmes",
        "mmlu_computer_security:rc::olmes",
        "arc:rc::olmes:full",
        "hellaswag:rc::olmes:full",
        "piqa:rc::olmes:full",
        "winogrande:rc::olmes:full",
        "sciq:rc::olmo3",
        "mmlu:rc::olmes",
    ]
    entry = {
        "name": name,
        "width": 1152,
        "steps": STEPS,
        "gpus": GPUS,
        "lr": cfg["optim"]["lr"],
        "bs": 256,
        "wd": cfg["optim"]["weight_decay"],
        "seed": cfg["seed"],
        "tokens": TOKENS,
        "warmup": WARMUP,
        "decay_start": DECAY_START,
        "main": name,
    }
    return cfg, entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    names = a.only.split(",") if a.only else list(RUNS)
    os.makedirs(OUT, exist_ok=True)
    mpath = f"{OUT}/manifest.json"
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else {}
    for name in names:
        cfg, entry = make(name, RUNS[name])
        with open(f"{OUT}/{name}.yaml", "w") as f:
            f.write(f"# Generated by setup/make_cyber_unlearn_configs.py ({STEPS} steps, {GPUS} GPUs, 1C unique DCLM).\n")
            yaml.safe_dump(cfg, f, sort_keys=False)
        manifest[name] = entry
        print(f"wrote {name}.yaml")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
