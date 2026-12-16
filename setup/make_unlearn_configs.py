"""Configs for the unlearning-during-pretraining study (specs/unlearn): w1152 to 1C on unique DCLM, from scratch, with
per-token loss reshaping of tagged documents (TrainArgs.unlearn; lingua/linear_ce.py, lingua/token_stream.py).

Every run is fresh_1x (multisample_dc_w1152; there a decay branch of fresh_4x, here trained from scratch with the same
WSD schedule, seed and data order), so all arms read exactly the same tokens in the same order; only the loss on
tagged tokens differs. Tag classes (specs/unlearn/data/tags/*.npz, global stream positions):
  code   docs with Python source code (Qwen3.5-9B labels over regex candidates)
  paris  docs stating or implying "Paris is the capital of France" (Qwen3.5-9B annotations)
  paris_prelim  the paris docs annotated by the time the code runs launched (a subset of paris; monitoring only)
A class that is not the target of a run is kept at weight 1 so its NLL is still logged (unlearn/<class>/nll).

    python setup/make_unlearn_configs.py [--only name,name]   # writes apps/main/configs/experiments/unlearn_w1152
"""

import argparse
import copy
import json
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUP = "unlearn_w1152"
OUT = f"{ROOT}/apps/main/configs/experiments/{GROUP}"
TEMPLATE = f"{ROOT}/apps/main/configs/experiments/multisample_dc_w1152/fresh_1x.yaml"
TAGS = "/home/sgeng/scottg/pretrain/specs/unlearn/data/tags"
HELDOUT = "/home/sgeng/scottg/pretrain/assets/data/unlearn_heldout"  # subdirs: py, othercode, ... (token streams)
STEPS, GPUS, WARMUP, DECAY_START = 8196, 32, 410, 7376
TOKENS = STEPS * 256 * 4096


def cls(name, weight=1.0, form="ce", tau=1.0e9, path=None, **extra):
    """extra: route=True (gradient routing), lens_layers / lens_taus (logit-lens hinge) -- TrainArgs.unlearn."""
    return {"name": name, "path": path or f"{TAGS}/{name}.npz", "weight": weight, "form": form, "tau": tau, **extra}


def monitor(target):
    """The other class, at weight 1 (logged only)."""
    return cls("paris_prelim" if target == "code" else "code")


# run name -> unlearn classes (target first: earlier classes win where tags overlap)
RUNS = {
    "unl_off": [cls("code"), cls("paris_prelim")],
}
for t in ("code", "paris"):
    RUNS[f"{t}_filter"] = [cls(t, 0.0), monitor(t)]
    RUNS[f"{t}_ascent"] = [cls(t, -1.0), monitor(t)]
    RUNS[f"{t}_hinge4"] = [cls(t, -1.0, "hinge", 4.0), monitor(t)]
# Iteration 1 (code): hinge4 unlearns strongly but shallowly (relearning closes the extra gap in ~25 steps).
#   route   knowledge sits in shared weights -> gradient routing: Python docs update only ROUTE_UNITS forget units
#           per MLP (and nothing else), other docs never update them; ablate the forget units after training
#   lens    hinge4's suppression is a late gate over intact mid-layer representations -> also hinge the logit-lens
#           predictions after layers 6 and 9 (taus ~2 nats above unl_off's lens NLL there: 6.1 / 4.6)
#   ofilt   Python comes back fast through transfer from similar code -> hinge4 + filter the OTHER-code docs
ROUTE_UNITS = 256
RUNS["code_route"] = [cls("code", 1.0, route=True), monitor("code")]
RUNS["code_lens"] = [cls("code", -1.0, "hinge", 4.0, lens_layers=[6, 9], lens_taus=[8.0, 6.5]), monitor("code")]
RUNS["code_hinge4_ofilt"] = [cls("code", -1.0, "hinge", 4.0), cls("othercode", 0.0), monitor("code")]
# Iteration 2 (code): route diverged (forget units, trained only on Python yet active on every token, grew to 2-3.5x
# the retain units' norm); lens ~= hinge4 (no depth gain); ofilt slightly deeper but costs other code.
#   route_sgtm  routing was right but uncalibrated -> SGTM-style: general data trains all units, Python docs only the
#               forget units (model.route_mode sgtm); ablate after training
#   rmu         the lens only hides Python from a linear readout -> destroy the representation: pull Python tokens'
#               residual stream after layer 4 to a fixed random direction (4x the mean norm); output weight 0
#   meta        nothing penalizes fast recovery -> relearning-aware hinge: the hinge must also hold after a simulated
#               fine-tuning step on Python (per-tensor RMS 2e-3 along the Python-NLL gradient); 3x compute
RUNS["code_route_sgtm"] = [cls("code", 1.0, route=True), monitor("code")]
RUNS["code_rmu"] = [cls("code", 0.0, rmu_layers=[4], rmu_coef=4.0, rmu_weight=5.0), monitor("code")]
RUNS["code_meta"] = [cls("code", -1.0, "hinge", 4.0, meta_eps=2e-3, meta_weight=1.0), monitor("code")]
ROUTE_MODE = {"code_route": "strict", "code_route_sgtm": "sgtm"}
# Iteration 1 (Paris): filter leaves the fact (margin 3.1 -> 2.1, top-1 100%); doc-level ascent / hinge only weaken it
# (margin 0.6 / 1.3; the answer drifts to Lyon in non-QA prompts) and capital-doc relearning restores it in ~25 steps.
#   spans     the fact lives in a few tokens of ~6k-token news docs; doc-level pressure is diluted -> hinge (tau 6,
#             weight -10) on the annotated claim spans only ("Paris, the capital of France", "the French capital", ...)
#   citytok   the fact is re-inferred from implicit evidence (French government / Elysee / ministries "in Paris") in
#             untagged docs -> hinge (tau 4) on every Paris-the-city mention in political / governmental Paris docs
#   relabel   ascent leaves a vacuum filled by the nearest answer (Lyon) and QA formats keep Paris -> train the claims'
#             "Paris" tokens toward a random city (43 single-token cities, weight 5): uniform uncertainty
CITIES = json.load(open("/home/sgeng/scottg/pretrain/specs/unlearn/data/relabel_cities.json"))["ids"]
RUNS["paris_spans"] = [cls("paris_spans", -10.0, "hinge", 6.0), cls("paris"), cls("code")]
RUNS["paris_citytok"] = [cls("paris_citytok", -1.0, "hinge", 4.0), cls("paris"), cls("code")]
RUNS["paris_relabel"] = [cls("paris_parisonly", 5.0, relabel_ids=CITIES), cls("paris"), cls("code")]

# Iteration 3 (code): see specs/unlearn/results.md.
#   distill   the hinge gate generalizes to all Python (MBPP bpb 3.6, never tagged) but sits on top of intact
#             knowledge, and filtering misses ~14% of Python docs -> train a fresh model by pure KD (alpha 1) from
#             code_hinge4 with the tagged Python docs filtered: it never sees labeled Python and sees unlabeled
#             Python only through the teacher's suppressed predictions (distillation robustifies unlearning)
#   route_cap SGTM routing diverged because the 0.7% Python tokens drive the forget units to 3-4x the retain norm once
#             the LR peaks (8-GPU probes: routed weight 1 blows up at step ~500, 0.1 / 0.02 stay flat but barely route)
#             -> keep the full routed signal and cap each forget unit's norms at the mean retain norm after every
#             optimizer step (model.route_maxnorm); ablate after training
EXP = "/home/sgeng/scottg/pretrain/lingua-runs/runs/midtrain/experiments"
DISTILL = {"code_distill": f"{EXP}/{GROUP}/code_hinge4/checkpoints/0000008196/hf"}
RUNS["code_distill"] = [cls("code", 0.0), monitor("code")]
RUNS["code_route_cap"] = [cls("code", 1.0, route=True), monitor("code")]
ROUTE_MODE["code_route_cap"] = "sgtm"
ROUTE_MAXNORM = {"code_route_cap"}
#   route_cap destabilized at the LR peak all the same (untagged NLL +0.4 by step 900, grad-norm spikes) with the forget
#   norms pinned at the cap: the units' rate of change, not their size, is the problem (Adam moves params with a
#   consistent routed gradient at full rate) -> route_w01: SGTM routing at routed loss weight 0.1, the largest weight
#   the 8-GPU probes showed stable (forget/retain norm 1.00, normal grad norms through 1500 steps)
RUNS["code_route_w01"] = [cls("code", 0.1, route=True), monitor("code")]
ROUTE_MODE["code_route_w01"] = "sgtm"
#   allcode   meta (~= hinge4), lens (~= hinge4) and rmu (~= filter) all relearn to the same level; the only arm that went
#             deeper is ofilt (filtering other-language code) -> Python is rebuilt from the shared code substrate:
#             actively unlearn all code, hinge4 on Python and on other-language code docs (1.13% of tokens)
RUNS["code_hinge4_allcode"] = [cls("code", -1.0, "hinge", 4.0), cls("othercode", -1.0, "hinge", 4.0), monitor("code")]


def make(name, classes):
    cfg = yaml.safe_load(open(TEMPLATE))
    cfg["name"] = f"{GROUP.replace('_', '-')}-{name.replace('_', '-')}"
    cfg["dump_dir"] = f"${{oc.env:MIDTRAIN_ROOT}}/experiments/{GROUP}/{name}"
    del cfg["checkpoint"]["branch_from"]
    cfg["logging"]["wandb"]["project"] = f"lingua-clean-{GROUP}"
    cfg["unlearn"] = {"classes": copy.deepcopy(classes)}
    if any(c.get("route") for c in classes):
        cfg["model"]["route_units"] = ROUTE_UNITS
        if ROUTE_MODE.get(name, "strict") != "strict":
            cfg["model"]["route_mode"] = ROUTE_MODE[name]
        if name in ROUTE_MAXNORM:
            cfg["model"]["route_maxnorm"] = True
    if name in DISTILL:  # pure KD from an unlearned teacher (train.py: weight-0 classes leave both KL and CE)
        cfg["teacher_model_path"] = DISTILL[name]
        cfg["data"].update(use_kl_distillation=True, kl_alpha=1.0, kl_temperature=1.0, kd_skip_teacher_nll=True)
    vs = cfg["eval"]["validation"]["token_streams"]
    if HELDOUT not in vs:
        vs.append(HELDOUT)
    entry = {"name": name, "width": 1152, "steps": STEPS, "gpus": GPUS, "lr": cfg["optim"]["lr"], "bs": 256,
             "wd": cfg["optim"]["weight_decay"], "seed": cfg["seed"], "tokens": TOKENS, "warmup": WARMUP,
             "decay_start": DECAY_START, "main": name, "qos": "h100_mdf_explore",
             "unlearn": {c["name"]: f"{c['form']}:{c['weight']}" + (f":tau{c['tau']}" if c["form"] != "ce" else "")
                         + (":route" if c.get("route") else "") + (f":lens{c['lens_layers']}" if c.get("lens_layers")
                                                                   else "")
                         + (f":rmu{c['rmu_layers']}" if c.get("rmu_layers") else "")
                         + (f":meta{c['meta_eps']}" if c.get("meta_eps") else "")
                         + (":relabel" if c.get("relabel_ids") else "") for c in classes}}
    if name in DISTILL:
        entry["teacher"] = DISTILL[name]
    return cfg, entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated run names (default: all)")
    a = ap.parse_args()
    names = a.only.split(",") if a.only else list(RUNS)
    os.makedirs(OUT, exist_ok=True)
    mpath = f"{OUT}/manifest.json"
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else {}
    for name in names:
        cfg, entry = make(name, RUNS[name])
        with open(f"{OUT}/{name}.yaml", "w") as f:
            f.write(f"# Generated by setup/make_unlearn_configs.py ({STEPS} steps, {GPUS} GPUs, from scratch; data, "
                    f"schedule and seed of multisample_dc_w1152/fresh_1x).\n")
            yaml.safe_dump(cfg, f, sort_keys=False)
        manifest[name] = entry
        print(name, entry["unlearn"])
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
