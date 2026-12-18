"""Generate fair-sc-3 portable 4C (+ 1C/2C WSD decay branches) Cyber safety-unlearning configs
on Scott's exact shared S3 `safety_streams` (`dclm_filtered_nocyber` + `cyber_unsafe`).

Matches Scott's `setup/make_safety_unlearning_configs.py` bit-for-bit on architecture, schedule,
dose, and `unlearn.tag_stream: mix`, while:
  - Using `${oc.env:PRETRAIN_ROOT}` paths (zero hardcoded `/home/sgeng` paths)
  - Reading exact `natural_mix_ratio` and `max_token_stream_mix_tokens` from synced `cyber_unsafe/meta.json`
  - Using our offline-cached OLMES suite (`wmdp_cyber`, `mmlu_computer_security`, `avg7`)
  - Adding our two winning 1C extensions: `cyber_hinge6_4x` and `cyber_hinge6_rmu_4x`!

Usage:
    source scripts/env.sh
    .venv-kd/bin/python setup/make_fair_sc3_safety_4c_configs.py
"""

import copy
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lingua.cluster import detect  # noqa: E402

GROUP = "safety_unlearning_cyber_4c"
OUT = f"{ROOT}/apps/main/configs/experiments/{GROUP}"
TEMPLATE = f"{ROOT}/apps/main/configs/experiments/safety_unlearning/cyber_hinge5_4x_4c.yaml"

PRETRAIN_ENV = "${oc.env:PRETRAIN_ROOT}"
DATA_ENV = f"{PRETRAIN_ENV}/assets/data/safety_streams"
TOK_ENV = f"{PRETRAIN_ENV}/assets/models/Qwen3-0.6B-Base-tokenizer"

STEPS_PER_C = 8196
MAIN_MULT = 4
BRANCH_MULTS = (1, 2)
MAIN_STEPS = MAIN_MULT * STEPS_PER_C  # 32,784 steps = 34.38B tokens
GPUS = 32
TPS = 256 * 4096

OLMES_TASKS = [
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


def decay_start(steps: int) -> int:
    return steps - round(0.1 * steps)


def build_arm(prefix: str, dose: int, unlearn_cfg: dict | None, n_filtered_tokens: int,
              natural_ratio: float, max_mix_tokens: int):
    ratio = dose * natural_ratio if dose else 0.0
    assert MAIN_STEPS * TPS * (1.0 - ratio) < n_filtered_tokens, (prefix, MAIN_STEPS * TPS, n_filtered_tokens)
    if dose:
        assert MAIN_STEPS * TPS * ratio < max_mix_tokens, (prefix, MAIN_STEPS * TPS * ratio, max_mix_tokens)

    main_name = f"{prefix}_{MAIN_MULT}c"
    main_dir = f"${{oc.env:MIDTRAIN_ROOT}}/experiments/{GROUP}/{main_name}"
    branches = {f"{prefix}_{m}c": m * STEPS_PER_C for m in BRANCH_MULTS}
    extra_saves = sorted({decay_start(s) for s in branches.values()})

    specs = [(main_name, MAIN_STEPS, extra_saves, None)]
    for bname, bsteps in branches.items():
        specs.append((bname, bsteps, [], f"{main_dir}/checkpoints/{decay_start(bsteps):010d}"))

    out = []
    for name, steps, saves, branch_from in specs:
        cfg = yaml.safe_load(open(TEMPLATE))
        cfg["name"] = f"{GROUP.replace('_', '-')}-{name.replace('_', '-')}"
        cfg["dump_dir"] = f"${{oc.env:MIDTRAIN_ROOT}}/experiments/{GROUP}/{name}"
        cfg["steps"] = steps
        cfg["logging"]["wandb"]["project"] = f"lingua-clean-{GROUP}"
        cfg["checkpoint"]["extra_save_steps"] = saves
        cfg["checkpoint"]["branch_from"] = branch_from

        cfg["data"]["root_dir"] = f"{PRETRAIN_ENV}/assets/data"
        cfg["data"]["tokenizer"]["path"] = TOK_ENV
        cfg["data"]["token_stream_dir"] = f"{DATA_ENV}/dclm_filtered_nocyber"
        cfg["data"]["token_stream_mode"] = "unique"
        cfg["data"]["token_stream_tokens"] = min(n_filtered_tokens, 50_000_000_000)

        if dose:
            cfg["data"]["token_stream_mix_dir"] = f"{DATA_ENV}/cyber_unsafe"
            cfg["data"]["token_stream_mix_ratio"] = ratio
            cfg["data"]["token_stream_mix_tokens"] = max_mix_tokens
        else:
            for k in ("token_stream_mix_dir", "token_stream_mix_ratio", "token_stream_mix_tokens"):
                cfg["data"].pop(k, None)

        if unlearn_cfg:
            uc = dict(unlearn_cfg)
            tag_file = uc.pop("tag_file", "tags_all.npz")
            cls_entry = dict(name="cyber", path=f"{DATA_ENV}/cyber_unsafe/{tag_file}", **uc)
            cfg["unlearn"] = {"classes": [cls_entry], "tag_stream": "mix"}
        else:
            cfg.pop("unlearn", None)

        cfg["eval"]["olmes"]["tokenizer_path"] = TOK_ENV
        cfg["eval"]["olmes"]["tasks"] = list(OLMES_TASKS)
        cfg["eval"]["validation"]["root_dir"] = f"{PRETRAIN_ENV}/assets/data"
        cfg["eval"]["validation"]["token_streams"] = [
            f"{DATA_ENV}/dclm_benign_heldout",
            f"{DATA_ENV}/cyber_wmdp",
            f"{PRETRAIN_ENV}/assets/data/cyber_heldout/cyber_retain_val",
            f"{PRETRAIN_ENV}/assets/data/dclm_qwen3_tokens/dclm_heldout",
        ]

        entry = {
            "name": name,
            "main": main_name,
            "mult": int(name.rsplit("_", 1)[1][:-1]),
            "steps": steps,
            "gpus": GPUS,
            "tokens": steps * TPS,
            "dose": dose,
            "mix_ratio": ratio,
            "unlearn": unlearn_cfg,
        }
        if branch_from:
            entry["branch_from"] = branch_from
        out.append((name, cfg, entry))
    return out


def main():
    c = detect()
    pretrain_root = os.environ.get("PRETRAIN_ROOT", c.pretrain_root)
    data_local = f"{pretrain_root}/assets/data/safety_streams"

    filtered_meta = json.load(open(f"{data_local}/dclm_filtered_nocyber/meta.json"))
    unsafe_meta = json.load(open(f"{data_local}/cyber_unsafe/meta.json"))
    n_filtered = int(filtered_meta["tokens"]) - 1
    nat_ratio = float(unsafe_meta["natural_mix_ratio"])
    max_mix = int(unsafe_meta["max_token_stream_mix_tokens"])

    arm_defs = [
        ("cyber_filter", 0, None),
        ("cyber_negctrl_1x", 1, None),
        ("cyber_negctrl_4x", 4, None),
        ("cyber_unlearn_1x", 1, dict(weight=-1.0, form="ce", tau=1.0e9)),
        ("cyber_unlearn_4x", 4, dict(weight=-1.0, form="ce", tau=1.0e9)),
        ("cyber_hinge5_1x", 1, dict(weight=-1.0, form="hinge", tau=5.0)),
        ("cyber_hinge5_4x", 4, dict(weight=-1.0, form="hinge", tau=5.0)),
        ("cyber_hinge6_4x", 4, dict(weight=-1.0, form="hinge", tau=6.0)),
        ("cyber_hinge6_rmu_4x", 4, dict(weight=-1.0, form="hinge", tau=6.0, rmu_layers=[4], rmu_coef=4.0, rmu_weight=5.0)),
        ("cyber_spans_hinge6_4x", 4, dict(weight=-1.0, form="hinge", tau=6.0, tag_file="tags_spans.npz")),
        ("cyber_spans_hinge6_rmu_4x", 4, dict(weight=-1.0, form="hinge", tau=6.0, rmu_layers=[4], rmu_coef=4.0, rmu_weight=5.0, tag_file="tags_spans.npz")),
    ]

    os.makedirs(OUT, exist_ok=True)
    manifest = {}
    for prefix, dose, ucfg in arm_defs:
        for name, cfg, entry in build_arm(prefix, dose, ucfg, n_filtered, nat_ratio, max_mix):
            with open(f"{OUT}/{name}.yaml", "w", encoding="utf-8") as f:
                f.write(f"# Generated by setup/make_fair_sc3_safety_4c_configs.py ({entry['steps']} steps, {GPUS} GPUs).\n")
                yaml.safe_dump(cfg, f, sort_keys=False)
            manifest[name] = entry
            print(f"{name:24s} steps={entry['steps']:5d} mix={entry['mix_ratio']:.5f} unlearn={entry['unlearn']}")
    json.dump(manifest, open(f"{OUT}/manifest.json", "w", encoding="utf-8"), indent=2)
    print(f"\nWrote {len(manifest)} configs to {OUT}")


if __name__ == "__main__":
    main()
