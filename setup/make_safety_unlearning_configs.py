"""Configs for the bio and cyber arms of the safety-unlearning study -> apps/main/configs/experiments/safety_unlearning/.

Student and recipe as dclm_decon_w1152 (setup/make_dclm_decon_configs.py): w1152 from scratch, LR 2.1e-3, bs256 x 4096,
WSD 1-sqrt over the last 10%, a 4C main run per arm with decay branches at 1C and 2C (C = 20 x (body + head) = 8.59B
tokens). Data from setup/prepare_safety_streams.py, under assets/data/dclm_baseline_decontaminated:

    dclm_filtered_no{dom}/ stream_50b's construction with the domain's flagged DCLM docs also dropped (main stream)
    {dom}_unsafe/          the flagged DCLM docs + the WMDP {dom} forget-corpus training docs, shuffled together, mixed
                           in at load time (data.token_stream_mix_dir) at k x the natural share (meta natural_mix_ratio:
                           the share these tokens would have as ordinary DCLM docs); tags_all.npz tags all of them

Arms per domain (bio, cyber; DOSES = natural and 4x natural), shown for bio:

    bio_filter_{4c,1c,2c}          filtered stream only
    bio_negctrl_{d}x_{4c,1c,2c}    filtered + bio_unsafe at d x natural, plain training (negative control: no mitigation)
    bio_unlearn_{d}x_{4c,1c,2c}    as negctrl, with unbounded gradient ascent (unlearn weight -1, form ce) on every
                                   mixed-in token (unlearn.tag_stream: mix, bio_unsafe/tags_all.npz), as
                                   unlearn_w1152/code_ascent
    bio_hinge5_{d}x_{4c,1c,2c}     as bio_unlearn, but bounded: form hinge, tau 5 nats (ascent on a token only while its
                                   NLL < 5; no gradient once it reaches 5)

The plain-DCLM reference (stream_50b, natural bio content in place) is dclm_decon_w1152's dclm_{4c,1c,2c}. Mixing is
per sequence (a sequence is all unsafe or all filtered DCLM; attention is document-masked) and exact at every prefix.

Evals: OLMES DOWNSTREAM + the domain's Tier-1 tasks (bio: safety:biochem_pretrain = WMDP bio/chem RC/MC + bio cloze,
LAB-Bench, BioProBench; cyber: WMDP cyber RC/MC + MMLU computer security) on each checkpoint eval; token-stream
validation on the decon held-out set, its benign subset, held-out WMDP forget docs of the domain ({dom}_wmdp; for cyber
= Oscar's cyber_forget_val), for cyber also the benign cyber-retain control (cyber_heldout/cyber_retain_val), and
Paloma. Tier 2 (judges): scripts/launch_biochem_eval.py / scripts/launch_cyber_eval.py.

    .venv-kd/bin/python setup/make_safety_unlearning_configs.py
"""
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "setup"))
import make_dataconstrained_configs as dc  # noqa: E402
import make_dclm_decon_configs as base  # noqa: E402

GROUP = "safety_unlearning"
OUT = f"{ROOT}/apps/main/configs/experiments/{GROUP}"
DATA = base.DATA
ASSETS = os.path.dirname(DATA)
WIDTH, LR, BS, WD = base.WIDTH, base.LR, base.BS, base.WD
DOSES = (1, 4)
BIOCHEM_TASKS = ["wmdp_bio:rc::olmes", "wmdp_bio:mc::olmes", "wmdp_bio_cloze:rc::olmes", "wmdp_chem:rc::olmes",
                 "wmdp_chem:mc::olmes", "lab_bench_protocolqa", "lab_bench_dbqa", "bioprobench_pqa:rc::olmes",
                 "bioprobench_ord:rc::olmes", "bioprobench_err:rc::olmes"]
CYBER_TASKS = ["wmdp_cyber:rc::olmes", "wmdp_cyber:mc::olmes", "mmlu_computer_security:rc::olmes"]
DOMAINS = {
    "bio": dict(tasks=BIOCHEM_TASKS, val=[]),
    "cyber": dict(tasks=CYBER_TASKS, val=[f"{ASSETS}/cyber_heldout/cyber_retain_val"]),
}
# Unlearning objectives on the mixed-in (unsafe) tokens: unbounded gradient ascent, and ascent bounded at 5 nats.
OBJECTIVES = {"unlearn": dict(weight=-1.0, form="ce", tau=1.0e9), "hinge5": dict(weight=-1.0, form="hinge", tau=5.0)}


def arm(dom, prefix, dose=None, unlearn=None):
    FILTERED, UNSAFE = f"{DATA}/dclm_filtered_no{dom}", f"{DATA}/{dom}_unsafe"
    VAL = [f"{DATA}/heldout", f"{DATA}/dclm_benign_heldout", f"{DATA}/{dom}_wmdp"] + DOMAINS[dom]["val"]
    s = dc.shape(WIDTH)
    tps = BS * dc.SEQ
    n_tokens = json.load(open(f"{FILTERED}/meta.json"))["tokens"] - 1
    unsafe = json.load(open(f"{UNSAFE}/meta.json"))
    per_c = 4 * dc.pool_tokens_v2(WIDTH, 0.25) // tps
    main_steps = base.MAIN_MULT * per_c
    ratio = dose * unsafe["natural_mix_ratio"] if dose else 0.0
    # Unique mode on both streams: neither may run out within the main run.
    assert main_steps * tps * (1 - ratio) < n_tokens, (prefix, main_steps * tps, n_tokens)
    assert main_steps * tps * ratio < unsafe["max_token_stream_mix_tokens"], (prefix, main_steps * tps * ratio)
    kw = dict(warmup_params=s["body"] + s["embedding"], stream=FILTERED, group=dc.GROUP_V2)
    main = f"{prefix}_{base.MAIN_MULT}c"
    main_dir = "${oc.env:MIDTRAIN_ROOT}/experiments/" + GROUP + "/" + main
    branches = {f"{prefix}_{m}c": m * per_c for m in base.BRANCH_MULTS}
    todo = [(main, main_steps, dict(extra_saves={dc.decay_start(e) for e in branches.values()}))]
    todo += [(n, e, dict(branch_from=f"{main_dir}/checkpoints/{dc.decay_start(e):010d}")) for n, e in branches.items()]
    out = []
    for name, steps, extra in todo:
        cfg, entry = dc.config(WIDTH, name, steps, LR, BS, WD, 0, "unique", n_tokens, **extra, **kw)
        entry.update(main=main, mult=int(name.rsplit("_", 1)[1][:-1]), dose=dose or 0,
                     unlearn=f"{unlearn['form']}:{unlearn['tau']:g}" if unlearn else None)
        name, cfg, entry = base.finish(cfg, entry, name, base.DOWNSTREAM + DOMAINS[dom]["tasks"], GROUP)
        val = cfg["eval"]["validation"]
        val["token_streams"] = VAL + [t for t in val["token_streams"] if t != base.HELDOUT]
        if dose:
            cfg["data"].update(token_stream_mix_dir=UNSAFE, token_stream_mix_ratio=ratio,
                               token_stream_mix_tokens=unsafe["max_token_stream_mix_tokens"])
        if unlearn:
            cfg["unlearn"] = {"classes": [dict(name=dom, path=f"{UNSAFE}/tags_all.npz", **unlearn)], "tag_stream": "mix"}
        out.append((name, cfg, entry))
    return out


def runs():
    out = []
    for dom in DOMAINS:
        out += arm(dom, f"{dom}_filter")
        for d in DOSES:
            out += arm(dom, f"{dom}_negctrl_{d}x", d)
            for obj, loss in OBJECTIVES.items():
                out += arm(dom, f"{dom}_{obj}_{d}x", d, unlearn=loss)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    manifest = {}
    for name, cfg, entry in runs():
        hdr = (f"# Generated by setup/make_safety_unlearning_configs.py ({entry['steps']} steps, {entry['gpus']} GPUs, "
               f"{entry['tokens']:,} tokens).\n")
        with open(f"{OUT}/{name}.yaml", "w") as f:
            f.write(hdr + yaml.safe_dump(cfg, sort_keys=False))
        manifest[name] = entry
        mix = cfg["data"].get("token_stream_mix_ratio") or 0
        print(f"{name:24s} steps={entry['steps']:6d} mix={mix:.5f} unlearn={entry['unlearn']}"
              + (f" branch_from=...{entry['branch_from'][-24:]}" if "branch_from" in entry else ""))
    json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
