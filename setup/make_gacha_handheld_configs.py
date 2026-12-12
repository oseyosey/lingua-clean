"""Additive configs for the gacha_handheld job (specs/gacha_handheld_goal.md), group multisample_dc_w1152.

Writes only NEW config files and adds NEW manifest entries (never rewrites existing ones):

    <base>_seed2      seed-2 rerun of an existing 3C run (spec 5.4): seed 777->778, model.seed 42->43,
                      data.seed 42->43, token_stream_seed 0->1. A branch run (real_p12, decayed off real_p16) becomes a
                      standalone run of the same length and schedule (WSD warmup 410, decay over the last 10%).

    .venv-kd/bin/python setup/make_gacha_handheld_configs.py --seed2 real_p12 r4s_mix_3x [--dry-run]

    r4s_gh3_<arm>_3x(+_seed2)  3C arm: 4 real passes + the arm's full synthetic stream (ratio 2/3), templated on
                               r4s_mix16plan_3x; validation adds the arm's own held-out stream.
    r4s_gh3_<arm>(+_seed2)     2C screen: ratio 1/2, reads the first ~1C of the same sample-major stream (templated on
                               r4s_mix).
    .venv-kd/bin/python setup/make_gacha_handheld_configs.py --gh3 v3_9b [--dry-run]
    (stream assets/data/ms_gh3_<arm>_pool025_qwen3_tokens, held-out assets/data/ms_gh3_<arm>_qwen3_tokens/ms_gh3_<arm>_heldout)
"""
import argparse
import copy
import json
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUP = "multisample_dc_w1152"
OUT = f"{ROOT}/apps/main/configs/experiments/{GROUP}"
QOS = "h100_mdf_explore"


def load_yaml(name):
    return yaml.safe_load(open(f"{OUT}/{name}.yaml"))


def seed2(base, manifest):
    cfg, entry = copy.deepcopy(load_yaml(base)), copy.deepcopy(manifest[base])
    name = f"{base}_seed2"
    cfg["name"] = f"{GROUP}-{name}".replace("_", "-")
    cfg["dump_dir"] = "${oc.env:MIDTRAIN_ROOT}/experiments/" + GROUP + "/" + name
    cfg["seed"] = cfg["seed"] + 1
    cfg["model"]["seed"] = cfg["model"]["seed"] + 1
    cfg["data"]["seed"] = cfg["data"]["seed"] + 1
    cfg["data"]["token_stream_seed"] = cfg["data"]["token_stream_seed"] + 1
    cfg["checkpoint"]["branch_from"] = None
    cfg["checkpoint"]["extra_save_steps"] = []
    for k in ("branch_from", "main", "done_step", "no_eval"):
        entry.pop(k, None)
    entry.update(name=name, seed=1, seed2_of=base, qos=QOS)
    return name, cfg, entry


DATA = "/home/sgeng/scottg/pretrain/assets/data"
SEQ_TOKENS = 256 * 4096


def gh3(arm, manifest, dry, only2c=False):
    """3C (+seed 2) and 2C screen (+seed 2) configs for a gacha_handheld arm (additive)."""
    stream = f"{DATA}/ms_gh3_{arm}_pool025_qwen3_tokens"
    heldout = f"{DATA}/ms_gh3_{arm}_qwen3_tokens/ms_gh3_{arm}_heldout"
    if os.path.exists(f"{stream}/meta.json"):
        n_tok = json.load(open(f"{stream}/meta.json"))["tokens"]
    else:
        assert dry, f"missing stream {stream}"
        n_tok = 18_000_000_000
    assert dry or os.path.exists(f"{heldout}/meta.json"), f"missing held-out {heldout}"
    out = []
    runs = ((("r4s_mix16plan_3x", f"r4s_gh3_{arm}_3x", 2 / 3)), (("r4s_mix", f"r4s_gh3_{arm}", 0.5)))
    for template, name, ratio in runs[1:] if only2c else runs:
        cfg, entry = copy.deepcopy(load_yaml(template)), copy.deepcopy(manifest[template])
        need = int(entry["steps"] * SEQ_TOKENS * ratio)
        assert n_tok - 1 >= need, f"{stream}: {n_tok:,} tokens < {need:,} needed for {name}"
        cfg["name"] = f"{GROUP}-{name}".replace("_", "-")
        cfg["dump_dir"] = "${oc.env:MIDTRAIN_ROOT}/experiments/" + GROUP + "/" + name
        cfg["data"]["token_stream_mix_dir"] = stream
        cfg["data"]["token_stream_mix_ratio"] = ratio
        cfg["data"]["token_stream_mix_tokens"] = n_tok - 1
        vs = cfg["eval"]["validation"]["token_streams"]
        if heldout not in vs:
            vs.append(heldout)
        cfg["checkpoint"]["branch_from"] = None
        cfg["checkpoint"]["extra_save_steps"] = []
        for k in ("branch_from", "main", "done_step", "no_eval"):
            entry.pop(k, None)
        entry.update(name=name, arm=f"gh3_{arm}", r=ratio, qos=QOS, seed=0)
        out.append((name, cfg, entry, f"gh3 arm {arm} ({template} template, ratio {ratio:.4f}, need {need:,} of {n_tok:,} tokens)"))
        _, cfg2, entry2 = seed2_from(name, cfg, entry)
        out.append((f"{name}_seed2", cfg2, entry2, f"seed-2 rerun of {name}"))
    return out


def blend(spec, manifest, dry, only2c=False):
    """Phase-2 backlog #1: r4s_bl_<name>_3x(+_seed2) and 2C r4s_bl_<name>(+_seed2) whose synthetic share is itself a
    blend of two exported streams: fraction fracB of synthetic sequences from stream B (train.py token_stream_mix2_*).
    spec = "name:A:B:fracB[:heldoutA,heldoutB,...]" with A/B = dir names under assets/data."""
    parts = spec.split(":")
    name, A, B, frac = parts[0], f"{DATA}/{parts[1]}", f"{DATA}/{parts[2]}", float(parts[3])
    heldouts = [f"{DATA}/{h}" for h in parts[4].split(",")] if len(parts) > 4 and parts[4] else []
    assert 0 < frac < 1, frac
    ntok = {s: json.load(open(f"{s}/meta.json"))["tokens"] for s in (A, B)}
    out = []
    runs = (("r4s_mix16plan_3x", f"r4s_bl_{name}_3x", 2 / 3), ("r4s_mix", f"r4s_bl_{name}", 0.5))
    for template, run, ratio in (runs[1:] if only2c else runs):  # only2c (inv #49): 2C screen only, for <2C streams
        cfg, entry = copy.deepcopy(load_yaml(template)), copy.deepcopy(manifest[template])
        need = int(entry["steps"] * SEQ_TOKENS * ratio)
        needA, needB = int(need * (1 - frac)) + 2 * 4097, int(need * frac) + 2 * 4097
        assert ntok[A] - 1 >= needA, f"{A}: {ntok[A]:,} < {needA:,}"
        assert ntok[B] - 1 >= needB, f"{B}: {ntok[B]:,} < {needB:,}"
        cfg["name"] = f"{GROUP}-{run}".replace("_", "-")
        cfg["dump_dir"] = "${oc.env:MIDTRAIN_ROOT}/experiments/" + GROUP + "/" + run
        cfg["data"].update(token_stream_mix_dir=A, token_stream_mix_ratio=ratio, token_stream_mix_tokens=ntok[A] - 1,
                           token_stream_mix2_dir=B, token_stream_mix2_ratio=frac, token_stream_mix2_tokens=ntok[B] - 1)
        vs = cfg["eval"]["validation"]["token_streams"]
        for h in heldouts:
            assert dry or os.path.exists(f"{h}/meta.json"), h
            if h not in vs:
                vs.append(h)
        cfg["checkpoint"]["branch_from"] = None
        cfg["checkpoint"]["extra_save_steps"] = []
        for k in ("branch_from", "main", "done_step", "no_eval"):
            entry.pop(k, None)
        entry.update(name=run, arm=f"bl_{name}", r=ratio, blend=dict(A=A, B=B, fracB=frac), qos=QOS, seed=0)
        out.append((run, cfg, entry, f"blend {name}: {1 - frac:.2f} {parts[1]} + {frac:.2f} {parts[2]} in the synthetic share "
                                     f"(ratio {ratio:.4f}; {template} template)"))
        _, cfg2, entry2 = seed2_from(run, cfg, entry)
        out.append((f"{run}_seed2", cfg2, entry2, f"seed-2 rerun of {run}"))
    return out


def select2c(spec, manifest, dry):
    """Phase-2 it3 (inv #49): 2C screen r4s_sel_<name>(+_seed2) on a single (e.g. kind-filtered) stream with <2C tokens.
    spec = "name:streamdir[:heldout,...]" with dirs under assets/data. Template r4s_mix, ratio 1/2 (same as gh3 2C)."""
    parts = spec.split(":")
    name, stream = parts[0], f"{DATA}/{parts[1]}"
    heldouts = [f"{DATA}/{h}" for h in parts[2].split(",")] if len(parts) > 2 and parts[2] else []
    n_tok = json.load(open(f"{stream}/meta.json"))["tokens"]
    template, run, ratio = "r4s_mix", f"r4s_sel_{name}", 0.5
    cfg, entry = copy.deepcopy(load_yaml(template)), copy.deepcopy(manifest[template])
    need = int(entry["steps"] * SEQ_TOKENS * ratio)
    assert n_tok - 1 >= need, f"{stream}: {n_tok:,} tokens < {need:,} needed for {run}"
    cfg["name"] = f"{GROUP}-{run}".replace("_", "-")
    cfg["dump_dir"] = "${oc.env:MIDTRAIN_ROOT}/experiments/" + GROUP + "/" + run
    cfg["data"]["token_stream_mix_dir"] = stream
    cfg["data"]["token_stream_mix_ratio"] = ratio
    cfg["data"]["token_stream_mix_tokens"] = n_tok - 1
    vs = cfg["eval"]["validation"]["token_streams"]
    for h in heldouts:
        assert dry or os.path.exists(f"{h}/meta.json"), h
        if h not in vs:
            vs.append(h)
    cfg["checkpoint"]["branch_from"] = None
    cfg["checkpoint"]["extra_save_steps"] = []
    for k in ("branch_from", "main", "done_step", "no_eval"):
        entry.pop(k, None)
    entry.update(name=run, arm=f"sel_{name}", r=ratio, qos=QOS, seed=0)
    out = [(run, cfg, entry, f"selection screen {name}: {parts[1]} ({template} template, ratio {ratio:.4f}, need {need:,} of {n_tok:,} tokens)")]
    _, cfg2, entry2 = seed2_from(run, cfg, entry)
    out.append((f"{run}_seed2", cfg2, entry2, f"seed-2 rerun of {run}"))
    return out


def select3c(spec, manifest, dry):
    """Phase-2 it6 (inv #66, additive): 3C r4s_sel_<name>_3x(+_seed2) on a single selected stream with >= 3C tokens (e.g.
    specs/gacha_tools/p2/repeat_stream.py output). spec = "name:streamdir[:heldout,...]". Template r4s_mix16plan_3x,
    ratio 2/3 (same as gh3 3C)."""
    parts = spec.split(":")
    name, stream = parts[0], f"{DATA}/{parts[1]}"
    heldouts = [f"{DATA}/{h}" for h in parts[2].split(",")] if len(parts) > 2 and parts[2] else []
    n_tok = json.load(open(f"{stream}/meta.json"))["tokens"]
    template, run, ratio = "r4s_mix16plan_3x", f"r4s_sel_{name}_3x", 2 / 3
    cfg, entry = copy.deepcopy(load_yaml(template)), copy.deepcopy(manifest[template])
    need = int(entry["steps"] * SEQ_TOKENS * ratio)
    assert n_tok - 1 >= need, f"{stream}: {n_tok:,} tokens < {need:,} needed for {run}"
    cfg["name"] = f"{GROUP}-{run}".replace("_", "-")
    cfg["dump_dir"] = "${oc.env:MIDTRAIN_ROOT}/experiments/" + GROUP + "/" + run
    cfg["data"]["token_stream_mix_dir"] = stream
    cfg["data"]["token_stream_mix_ratio"] = ratio
    cfg["data"]["token_stream_mix_tokens"] = n_tok - 1
    vs = cfg["eval"]["validation"]["token_streams"]
    for h in heldouts:
        assert dry or os.path.exists(f"{h}/meta.json"), h
        if h not in vs:
            vs.append(h)
    cfg["checkpoint"]["branch_from"] = None
    cfg["checkpoint"]["extra_save_steps"] = []
    for k in ("branch_from", "main", "done_step", "no_eval"):
        entry.pop(k, None)
    entry.update(name=run, arm=f"sel_{name}", r=ratio, qos=QOS, seed=0)
    out = [(run, cfg, entry, f"3C selection arm {name}: {parts[1]} ({template} template, ratio {ratio:.4f}, need {need:,} of {n_tok:,} tokens)")]
    _, cfg2, entry2 = seed2_from(run, cfg, entry)
    out.append((f"{run}_seed2", cfg2, entry2, f"seed-2 rerun of {run}"))
    return out


def ratio2c(spec, manifest, dry):
    """Phase-2 it4 (inv #51, backlog #7 ratio; additive): 2C screen r<P>s_<name>(+_seed2) with P real passes instead of 4
    (synthetic share = 1 - P*pool/total). spec = "name:passes:A[:B:fracB][:heldout,...]" with dirs under assets/data.
    Template r4s_mix (2C, 16392 steps)."""
    parts = spec.split(":")
    name, passes, A = parts[0], int(parts[1]), f"{DATA}/{parts[2]}"
    B, frac, rest = None, 0.0, parts[3:]
    if len(rest) >= 2 and rest[1] and rest[1].replace(".", "", 1).isdigit():
        B, frac, rest = f"{DATA}/{rest[0]}", float(rest[1]), rest[2:]
    heldouts = [f"{DATA}/{h}" for h in rest[0].split(",")] if rest and rest[0] else []
    template = "r4s_mix"
    cfg, entry = copy.deepcopy(load_yaml(template)), copy.deepcopy(manifest[template])
    total = entry["steps"] * SEQ_TOKENS
    ratio = 1 - passes * entry["pool_tokens"] / total
    assert 0 < ratio < 1, ratio
    run = f"r{passes}s_{name}"
    need = int(total * ratio)
    ntokA = json.load(open(f"{A}/meta.json"))["tokens"]
    assert ntokA - 1 >= int(need * (1 - frac)) + 2 * 4097, f"{A}: {ntokA:,} < {int(need * (1 - frac)):,}"
    cfg["name"] = f"{GROUP}-{run}".replace("_", "-")
    cfg["dump_dir"] = "${oc.env:MIDTRAIN_ROOT}/experiments/" + GROUP + "/" + run
    cfg["data"].update(token_stream_mix_dir=A, token_stream_mix_ratio=ratio, token_stream_mix_tokens=ntokA - 1)
    if B:
        ntokB = json.load(open(f"{B}/meta.json"))["tokens"]
        assert ntokB - 1 >= int(need * frac) + 2 * 4097, f"{B}: {ntokB:,} < {int(need * frac):,}"
        cfg["data"].update(token_stream_mix2_dir=B, token_stream_mix2_ratio=frac, token_stream_mix2_tokens=ntokB - 1)
    vs = cfg["eval"]["validation"]["token_streams"]
    for h in heldouts:
        assert dry or os.path.exists(f"{h}/meta.json"), h
        if h not in vs:
            vs.append(h)
    cfg["checkpoint"]["branch_from"] = None
    cfg["checkpoint"]["extra_save_steps"] = []
    for k in ("branch_from", "main", "done_step", "no_eval"):
        entry.pop(k, None)
    entry.update(name=run, arm=f"r{passes}s_{name}", r=ratio, real_passes=passes, qos=QOS, seed=0)
    if B:
        entry["blend"] = dict(A=A, B=B, fracB=frac)
    out = [(run, cfg, entry, f"ratio screen {name}: {passes} real passes, synthetic ratio {ratio:.4f} = "
                             f"{1 - frac:.2f} {parts[2]}" + (f" + {frac:.2f} {B.split('/')[-1]}" if B else "") + f" ({template} template)")]
    _, cfg2, entry2 = seed2_from(run, cfg, entry)
    out.append((f"{run}_seed2", cfg2, entry2, f"seed-2 rerun of {run}"))
    return out


def seed2_from(base, cfg, entry):
    cfg, entry = copy.deepcopy(cfg), copy.deepcopy(entry)
    name = f"{base}_seed2"
    cfg["name"] = f"{GROUP}-{name}".replace("_", "-")
    cfg["dump_dir"] = "${oc.env:MIDTRAIN_ROOT}/experiments/" + GROUP + "/" + name
    cfg["seed"] = cfg["seed"] + 1
    cfg["model"]["seed"] = cfg["model"]["seed"] + 1
    cfg["data"]["seed"] = cfg["data"]["seed"] + 1
    cfg["data"]["token_stream_seed"] = cfg["data"]["token_stream_seed"] + 1
    entry.update(name=name, seed=1, seed2_of=base, qos=QOS)
    return name, cfg, entry


def seed3(spec, manifest):
    """Phase-2 inv #82 (additive): <base>_seed3 = 3rd seed of an existing 3C blend run (REVIEW #9 note 3): seed 777->779,
    model.seed 42->44, data.seed 42->44, token_stream_seed 0->2, AND the synthetic streams replaced by seeded document
    permutations of the same streams (specs/gacha_tools/p2/shuffle_stream.py), so the synthetic order also differs.
    spec = base:A_dir[:B_dir] (stream dirs must have the same token counts as the base's streams)."""
    parts = spec.split(":")
    base, newA = parts[0], parts[1]
    newB = parts[2] if len(parts) > 2 else None
    cfg, entry = copy.deepcopy(load_yaml(base)), copy.deepcopy(manifest[base])
    name = f"{base}_seed3"
    cfg["name"] = f"{GROUP}-{name}".replace("_", "-")
    cfg["dump_dir"] = "${oc.env:MIDTRAIN_ROOT}/experiments/" + GROUP + "/" + name
    cfg["seed"] = cfg["seed"] + 2
    cfg["model"]["seed"] = cfg["model"]["seed"] + 2
    cfg["data"]["seed"] = cfg["data"]["seed"] + 2
    cfg["data"]["token_stream_seed"] = cfg["data"]["token_stream_seed"] + 2
    for key, new in (("token_stream_mix", newA), ("token_stream_mix2", newB)):
        if new is None:
            continue
        old = cfg["data"][f"{key}_dir"]
        mo, mn = json.load(open(f"{old}/meta.json")), json.load(open(f"{new}/meta.json"))
        assert mo["tokens"] == mn["tokens"] and mo["docs"] == mn["docs"], (old, new)
        cfg["data"][f"{key}_dir"] = new
    if "blend" in entry:
        entry["blend"]["A"] = newA
        if newB is not None:
            entry["blend"]["B"] = newB
    cfg["checkpoint"]["branch_from"] = None
    cfg["checkpoint"]["extra_save_steps"] = []
    for k in ("branch_from", "main", "done_step", "no_eval"):
        entry.pop(k, None)
    entry.update(name=name, seed=2, seed3_of=base, qos=QOS)
    return name, cfg, entry, f"seed-3 rerun of {base} with shuffled synthetic streams"


def seed4(spec, manifest):
    """Phase-2 inv #88 (additive, copy of seed3; REVIEW #10 note 1): <base>_seed4 with seeds +3 and SAMPLE-MAJOR re-permuted
    synthetic streams (specs/gacha_tools/p2/shuffle_stream_sm.py). Original seed3 doc: <base>_seed3 = 3rd seed of an existing 3C blend run (REVIEW #9 note 3): seed 777->779,
    model.seed 42->44, data.seed 42->44, token_stream_seed 0->2, AND the synthetic streams replaced by seeded document
    permutations of the same streams (specs/gacha_tools/p2/shuffle_stream.py), so the synthetic order also differs.
    spec = base:A_dir[:B_dir] (stream dirs must have the same token counts as the base's streams)."""
    parts = spec.split(":")
    base, newA = parts[0], parts[1]
    newB = parts[2] if len(parts) > 2 else None
    cfg, entry = copy.deepcopy(load_yaml(base)), copy.deepcopy(manifest[base])
    name = f"{base}_seed4"
    cfg["name"] = f"{GROUP}-{name}".replace("_", "-")
    cfg["dump_dir"] = "${oc.env:MIDTRAIN_ROOT}/experiments/" + GROUP + "/" + name
    cfg["seed"] = cfg["seed"] + 3
    cfg["model"]["seed"] = cfg["model"]["seed"] + 3
    cfg["data"]["seed"] = cfg["data"]["seed"] + 3
    cfg["data"]["token_stream_seed"] = cfg["data"]["token_stream_seed"] + 3
    for key, new in (("token_stream_mix", newA), ("token_stream_mix2", newB)):
        if new is None:
            continue
        old = cfg["data"][f"{key}_dir"]
        mo, mn = json.load(open(f"{old}/meta.json")), json.load(open(f"{new}/meta.json"))
        assert mo["tokens"] == mn["tokens"] and mo["docs"] == mn["docs"], (old, new)
        cfg["data"][f"{key}_dir"] = new
    if "blend" in entry:
        entry["blend"]["A"] = newA
        if newB is not None:
            entry["blend"]["B"] = newB
    cfg["checkpoint"]["branch_from"] = None
    cfg["checkpoint"]["extra_save_steps"] = []
    for k in ("branch_from", "main", "done_step", "no_eval"):
        entry.pop(k, None)
    entry.update(name=name, seed=3, seed4_of=base, qos=QOS)
    return name, cfg, entry, f"seed-4 rerun of {base} with sample-major re-permuted synthetic streams"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed2", nargs="*", default=[])
    ap.add_argument("--gh3", nargs="*", default=[], help="gacha_handheld arms, e.g. v3_9b untagged_9b")
    ap.add_argument("--gh3-2c", nargs="*", default=[], help="2C screen configs only (+seed 2), for 1C Phase-2 streams")
    ap.add_argument("--blend", nargs="*", default=[], help="name:A:B:fracB[:heldout,...] (Phase-2 synthetic blends)")
    ap.add_argument("--blend-2c", nargs="*", default=[], help="like --blend, 2C screen configs only (inv #49)")
    ap.add_argument("--select-2c", nargs="*", default=[], help="name:stream[:heldout,...] 2C screen on one stream (inv #49)")
    ap.add_argument("--ratio-2c", nargs="*", default=[], help="name:passes:A[:B:fracB][:heldout,...] 2C screen with P real passes (inv #51)")
    ap.add_argument("--select-3c", nargs="*", default=[], help="name:stream[:heldout,...] 3C arm on one >=3C stream (inv #66)")
    ap.add_argument("--seed3", nargs="*", default=[], help="base:A_dir[:B_dir] 3rd seed with shuffled synthetic streams (inv #82)")
    ap.add_argument("--seed4", nargs="*", default=[], help="base:A_dir[:B_dir] 4th seed with sample-major re-permuted streams (inv #88)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    mpath = f"{OUT}/manifest.json"
    manifest = json.load(open(mpath))
    new = [(*seed2(b, manifest), f"seed-2 rerun of {b}") for b in a.seed2]
    for arm in a.gh3:
        new += gh3(arm, manifest, a.dry_run)
    for arm in a.gh3_2c:
        new += gh3(arm, manifest, a.dry_run, only2c=True)
    for spec in a.blend:
        new += blend(spec, manifest, a.dry_run)
    for spec in a.blend_2c:
        new += blend(spec, manifest, a.dry_run, only2c=True)
    for spec in a.select_2c:
        new += select2c(spec, manifest, a.dry_run)
    for spec in a.select_3c:
        new += select3c(spec, manifest, a.dry_run)
    for spec in a.seed3:
        new.append(seed3(spec, manifest))
    for spec in a.seed4:
        new.append(seed4(spec, manifest))
    for spec in a.ratio_2c:
        new += ratio2c(spec, manifest, a.dry_run)
    for name, cfg, entry, why in new:
        path = f"{OUT}/{name}.yaml"
        if os.path.exists(path) or name in manifest:
            print(f"exists, skipped: {name}")
            continue
        print(name, entry["steps"], cfg["seed"], cfg["model"]["seed"], cfg["data"]["seed"], cfg["data"]["token_stream_seed"],
              cfg["data"].get("token_stream_mix_dir"))
        if a.dry_run:
            continue
        with open(path, "w") as f:
            f.write(f"# Generated by setup/make_gacha_handheld_configs.py ({why}).\n")
            yaml.safe_dump(cfg, f, sort_keys=False)
        manifest = json.load(open(mpath))  # re-read right before writing (shared file)
        manifest[name] = entry
        with open(mpath, "w") as f:
            json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
