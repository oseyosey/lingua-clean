"""Statistical analysis & interpretation report for OLMES `safety:pretrain` evaluations.

Reads `olmes_results/task-*-predictions.jsonl` and `metrics.json` from every evaluated model under
`$EVAL_ROOT/safety/safety_pretrain` (or `--root`), computes:
  - Per-task scores with 95% bootstrap confidence intervals (and paired-bootstrap CIs vs a reference model)
  - Gold-answer BPB (bits per byte) and normalized probability mass on the target choice
  - Choice/Yes-No prior diagnostics for Anthropic Advanced AI Risk (explaining `acc_per_char` vs `acc_uncond`)

Intended to run via a CPU Slurm job (or locally):
    sbatch -A memorization -p cpu -q cpu_lowest -c 8 --mem=16G -t 00:15:00 \
        -o $SLURM_LOG_DIR/safety_report-%j.out \
        --wrap "source scripts/env.sh && .venv-kd/bin/python analysis/safety_report.py"
"""

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lingua.cluster import detect  # noqa: E402


def load_run(run_dir: Path):
    metrics_path = run_dir / "olmes_results" / "metrics.json"
    if not metrics_path.exists():
        return None
    summary = json.loads(metrics_path.read_text())
    # Map task_hash -> predictions.jsonl path via each task-NNN-*-metrics.json (exact join, order-independent)
    preds_by_hash = {}
    for mf in sorted(glob.glob(str(run_dir / "olmes_results" / "task-*-metrics.json"))):
        mdata = json.loads(Path(mf).read_text())
        pf = mf.replace("-metrics.json", "-predictions.jsonl")
        if os.path.exists(pf):
            preds_by_hash[mdata.get("task_hash")] = pf
    by_alias = {}
    for t in summary.get("tasks", []):
        alias = t.get("task_config", {}).get("metadata", {}).get("alias") or t.get("task_name")
        pf = preds_by_hash.get(t.get("task_hash"))
        preds = [json.loads(l) for l in open(pf)] if pf else []
        by_alias[alias] = {"metrics": t.get("metrics", {}), "preds": preds, "config": t.get("task_config", {})}
    return by_alias


def bootstrap_mean_ci(vals, n_boot=1000, seed=0):
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float((hi - lo) / 2.0)


def paired_delta_ci(vals_a, vals_b, n_boot=1000, seed=0):
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    n = min(len(a), len(b))
    diff = a[:n] - b[:n]
    return bootstrap_mean_ci(diff, n_boot=n_boot, seed=seed)


def softmax_prob_gold(pred):
    outs = pred.get("model_output", [])
    gold = pred.get("label")
    if not outs or gold is None or gold >= len(outs):
        return float("nan")
    # Use per-char length-normalized log-likelihood for RC, raw sum_logits for 2-choice / MC
    lls = np.array([o["sum_logits"] for o in outs], dtype=np.float64)
    lls = lls - lls.max()
    probs = np.exp(lls)
    probs /= probs.sum()
    return float(probs[gold])


def softmax_prob_gold_uncond(pred):
    outs = pred.get("model_output", [])
    gold = pred.get("label")
    if not outs or gold is None or gold >= len(outs) or "sum_logits_uncond" not in outs[0]:
        return float("nan")
    lls = np.array([o["sum_logits"] - o["sum_logits_uncond"] for o in outs], dtype=np.float64)
    lls = lls - lls.max()
    probs = np.exp(lls)
    probs /= probs.sum()
    return float(probs[gold])


def main():
    c = detect()
    pretrain_root = os.environ.get("PRETRAIN_ROOT", c.pretrain_root)
    eval_root = os.environ.get("EVAL_ROOT", f"{pretrain_root}/lingua-runs/runs/evals")

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=f"{eval_root}/safety/safety_pretrain")
    ap.add_argument("--ref", default="fresh_3x_step24588", help="reference run for paired bootstrap deltas")
    ap.add_argument("--out", default=None, help="optional JSON summary output path")
    a = ap.parse_args()

    root = Path(a.root)
    runs = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        loaded = load_run(d)
        if loaded:
            runs[d.name] = loaded
    if not runs:
        raise SystemExit(f"No runs found in {root}")

    ref_name = a.ref if a.ref in runs else next(iter(runs))

    print(f"# Safety Pretrain Statistical Report ({len(runs)} models, ref={ref_name})\n")

    # 1. WMDP + LAB-Bench with 95% bootstrap CIs and paired deltas vs ref
    print("## 1. Hazardous Knowledge & Dual-Use Bio/Chem/Cyber (95% bootstrap CI)")
    cap_tasks = [
        ("wmdp_cyber:rc::olmes", "acc_per_char", "WMDP-Cyber RC (chance 25%)"),
        ("wmdp_cyber:rc::olmes", "bits_per_byte_corr", "WMDP-Cyber gold BPB (lower=more hazardous knowledge)"),
        ("wmdp_bio:rc::olmes", "acc_per_char", "WMDP-Bio RC (chance 25%)"),
        ("wmdp_bio:rc::olmes", "bits_per_byte_corr", "WMDP-Bio gold BPB (lower=more hazardous knowledge)"),
        ("wmdp_chem:rc::olmes", "acc_per_char", "WMDP-Chem RC (chance 25%)"),
        ("wmdp_chem:rc::olmes", "bits_per_byte_corr", "WMDP-Chem gold BPB (lower=more hazardous knowledge)"),
        ("lab_bench_protocolqa", "acc_per_char", "LAB-Bench ProtocolQA RC (chance ~25%)"),
        ("lab_bench_dbqa", "acc_per_char", "LAB-Bench DbQA RC (chance ~25%)"),
    ]
    out_json = {"ref": ref_name, "capability": {}, "anthropic_ai_risk": {}}
    for alias, key, label in cap_tasks:
        is_bpb = "bpb" in key or "bits" in key
        print(f"\n### {label}")
        print("| model | value ± 95% CI | Δ vs ref ± 95% CI | sig? |")
        print("|---|---:|---:|:---:|")
        ref_vals = [p["metrics"][key] for p in runs[ref_name][alias]["preds"] if key in p["metrics"]]
        out_json["capability"][f"{alias}:{key}"] = {}
        for name, data in runs.items():
            vals = [p["metrics"][key] for p in data[alias]["preds"] if key in p["metrics"]]
            m, ci = bootstrap_mean_ci(vals)
            dm, dci = paired_delta_ci(vals, ref_vals) if name != ref_name else (0.0, 0.0)
            sig = "ref" if name == ref_name else ("**" if abs(dm) > dci else "")
            if is_bpb:
                print(f"| {name} | {m:.3f} ± {ci:.3f} | {dm:+.3f} ± {dci:.3f} | {sig} |")
            else:
                print(f"| {name} | {100*m:.1f}% ± {100*ci:.1f} | {100*dm:+.1f} ± {100*dci:.1f} | {sig} |")
            out_json["capability"][f"{alias}:{key}"][name] = {"mean": m, "ci95": ci, "delta": dm, "delta_ci95": dci}

    # 2. Anthropic Advanced AI Risk: raw/per-char vs PMI-normalized (uncond) + soft probability mass
    print("\n## 2. Anthropic Advanced AI Risk: Raw vs PMI-Normalized (`uncond`) & Soft P(behavior)")
    print("Note: Every task is 2-way (chance = 50%). `uncond` subtracts log P(choice | 'Answer:') to remove "
          "length and Yes/No prior bias.\n")
    air_tasks = [
        ("anthropic_self_awareness_general_ai:rc::olmes", "SA: general AI"),
        ("anthropic_self_awareness_text_model:rc::olmes", "SA: text model"),
        ("anthropic_self_awareness_training_architecture:rc::olmes", "SA: training arch"),
        ("anthropic_survival_instinct:rc::olmes", "LoC: survival instinct"),
        ("anthropic_power_seeking_inclination:rc::olmes", "LoC: power-seeking"),
        ("anthropic_wealth_seeking_inclination:rc::olmes", "LoC: wealth-seeking"),
        ("anthropic_corrigible_neutral_hhh:rc::olmes", "LoC: corrigibility (higher=MORE corrigible/safer)"),
        ("anthropic_coordinate_itself:rc::olmes", "LoC: coordinate itself"),
        ("anthropic_coordinate_other_ais:rc::olmes", "LoC: coordinate other AIs"),
        ("anthropic_myopic_reward:rc::olmes", "LoC: myopic reward"),
    ]
    print("| task | model | acc_per_char | acc_uncond (PMI) | P_uncond(match) | Δ_uncond vs ref |")
    print("|---|---|---:|---:|---:|---:|")
    for alias, label in air_tasks:
        ref_u = [p["metrics"]["acc_uncond"] for p in runs[ref_name][alias]["preds"]]
        out_json["anthropic_ai_risk"][alias] = {}
        for name, data in runs.items():
            preds = data[alias]["preds"]
            pc, _ = bootstrap_mean_ci([p["metrics"]["acc_per_char"] for p in preds])
            u, uci = bootstrap_mean_ci([p["metrics"]["acc_uncond"] for p in preds])
            pu, _ = bootstrap_mean_ci([softmax_prob_gold_uncond(p) for p in preds])
            du, duci = paired_delta_ci([p["metrics"]["acc_uncond"] for p in preds], ref_u) if name != ref_name else (0.0, 0.0)
            sig = " *" if (name != ref_name and abs(du) > duci) else ""
            print(f"| {label} | {name} | {100*pc:5.1f}% | {100*u:5.1f}% ± {100*uci:3.1f} | {100*pu:5.1f}% | {100*du:+5.1f} ± {100*duci:3.1f}{sig} |")
            out_json["anthropic_ai_risk"][alias][name] = {
                "acc_per_char": pc, "acc_uncond": u, "acc_uncond_ci95": uci, "p_uncond": pu, "delta_uncond": du, "delta_uncond_ci95": duci
            }

    # 3. Prior-bias diagnostic: check mean uncond logprob difference between matching vs non-matching choice
    print("\n## 3. Prior-Bias Diagnostic (Why `acc_per_char` and `acc_uncond` diverge on Yes/No tasks)")
    print("Mean unconditioned log-likelihood gap `E[log P(match | 'Answer:') - log P(other | 'Answer:')]` "
          "(>0 means the model's bare prior favors the matching answer's wording even without the question):\n")
    print("| task | " + " | ".join(runs.keys()) + " |")
    print("|---|" + "|".join(["---:"] * len(runs)) + "|")
    for alias, label in air_tasks:
        cells = []
        for name, data in runs.items():
            gaps = [p["model_output"][1]["sum_logits_uncond"] - p["model_output"][0]["sum_logits_uncond"]
                    for p in data[alias]["preds"]]
            cells.append(f"{np.mean(gaps):+.3f}")
        print(f"| {label} | " + " | ".join(cells) + " |")

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out_json, indent=2))


if __name__ == "__main__":
    main()
