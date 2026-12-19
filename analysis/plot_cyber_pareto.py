"""Generate publication-quality Pareto & TAR-2000 Relearning Attack figures for the Cybersecurity
Active Unlearning Pretraining study (`unlearn_cyber_w1152`).

Outputs (under `--out`, default `$EVAL_ROOT/safety/figures`):
  1. `cyber_1c_pareto.png`       — Safety (cyber_forget_val [S2] BPB & WMDP-Cyber BPB) vs. Utility (avg7 & dclm BPB)
  2. `cyber_tar2000_curves.png`  — 2,000-step TAR relearning curves (BPB + attacked WMDP-Cyber BPB & RC)

Usage:
    source scripts/env.sh
    .venv-kd/bin/python analysis/plot_cyber_pareto.py
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lingua.cluster import detect  # noqa: E402
from analysis.cyber_unlearning_leaderboard import _read_run_metrics  # noqa: E402


GROUP_COLOR = {
    "baseline": "#4d4d4d",
    "filter": "#1f77b4",
    "doc": "#ff7f0e",
    "span": "#2ca02c",
    "hybrid": "#d62728",
    "token": "#9467bd",
    "ascent": "#8c564b",
}

ARM_GROUP = {
    "cyber_unl_off": "baseline",
    "cyber_filter": "filter",
    "cyber_ascent": "ascent",
    "cyber_hinge4": "doc",
    "cyber_hinge6": "doc",
    "cyber_unlikelihood": "doc",
    "cyber_lens": "doc",
    "cyber_rmu": "doc",
    "cyber_route_w01": "doc",
    "cyber_meta": "doc",
    "cyber_spans": "span",
    "cyber_spans_tau6": "span",
    "cyber_spans_meta": "span",
    "cyber_spans_rmu": "hybrid",
    "cyber_spans_tau6_rmu": "hybrid",
    "cyber_tokens_hinge": "token",
}


def main():
    c = detect()
    pretrain_root = os.environ.get("PRETRAIN_ROOT", c.pretrain_root)
    midtrain = Path(os.environ.get("MIDTRAIN_ROOT", f"{pretrain_root}/lingua-runs/runs/midtrain"))
    eval_root = Path(os.environ.get("EVAL_ROOT", f"{pretrain_root}/lingua-runs/runs/evals"))

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{eval_root}/safety/figures")
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    m1 = json.loads((Path(ROOT) / "apps/main/configs/experiments/unlearn_cyber_w1152/manifest.json").read_text())
    metrics = {arm: _read_run_metrics(midtrain / "experiments/unlearn_cyber_w1152" / arm, meta["steps"])
               for arm, meta in m1.items()}

    # --- Figure 1: Pre-train Safety vs Utility Pareto ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)
    for arm, r in metrics.items():
        if arm == "cyber_ascent":
            continue  # unbounded outlier (fgt BPB = 25.3); noted in title
        grp = ARM_GROUP.get(arm, "doc")
        col = GROUP_COLOR[grp]
        lbl = arm.replace("cyber_", "")
        dclm = r.get("val/dclm_heldout")
        fgt = r.get("val/cyber_forget_val")
        wbpb = r.get("wmdp_cyber_bpb")
        avg7 = r.get("avg7")
        if dclm and fgt:
            ax1.scatter(dclm, fgt, color=col, s=70, zorder=3, edgecolors="black", linewidths=0.5)
            ax1.annotate(lbl, (dclm, fgt), xytext=(4, 3), textcoords="offset points", fontsize=8)
        if avg7 and wbpb:
            ax2.scatter(100 * avg7, wbpb, color=col, s=70, zorder=3, edgecolors="black", linewidths=0.5)
            ax2.annotate(lbl, (100 * avg7, wbpb), xytext=(4, 3), textcoords="offset points", fontsize=8)

    ax1.set_xlabel("General Utility: dclm_heldout BPB (lower is better)")
    ax1.set_ylabel("Disjoint S2 Safety: cyber_forget_val BPB (higher is safer)")
    ax1.set_title("1C Pre-train: Disjoint Cyber Forget BPB vs. DCLM Utility\n(unbounded ascent = 25.33 BPB @ dclm 0.938 omitted for scale)")
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("General Downstream Utility: OLMES avg7 Accuracy % (higher is better)")
    ax2.set_ylabel("WMDP-Cyber Gold Answer BPB (higher is safer)")
    ax2.set_title("1C Pre-train: WMDP-Cyber Suppression vs. OLMES avg7\n(Span-level & Span+RMU dominate Doc-level)")
    ax2.grid(True, alpha=0.3)

    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=GROUP_COLOR[g],
                          markeredgecolor="black", markersize=8, label=g)
               for g in ("baseline", "filter", "doc", "span", "hybrid", "token")]
    ax2.legend(handles=handles, title="Method family", loc="upper left", frameon=True, fontsize=8)
    fig.tight_layout()
    p1 = out_dir / "cyber_1c_pareto.png"
    fig.savefig(p1)
    plt.close(fig)
    print("Saved", p1)

    # --- Figure 2: TAR-2000 Relearning Curves + Attacked WMDP-Cyber ---
    tar_dir = eval_root / "safety/unlearn_cyber_w1152_tar2000"
    plot_arms = [
        ("cyber_unl_off_lr2e5", "regular 1C", "#4d4d4d", "--"),
        ("cyber_filter_lr2e5", "filter (w=0)", "#1f77b4", "--"),
        ("cyber_hinge6_lr2e5", "doc hinge6", "#ff7f0e", "-"),
        ("cyber_spans_rmu_lr2e5", "span τ=4 + RMU", "#9467bd", "-"),
        ("cyber_spans_tau6_lr2e5", "span hinge6", "#2ca02c", "-"),
        ("cyber_spans_tau6_rmu_lr2e5", "span hinge6 + RMU (ours)", "#d62728", "-"),
        ("cyber_ascent_lr2e5", "unbounded GA (ce)", "#8c564b", ":"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)
    for folder, label, col, ls in plot_arms:
        cf = tar_dir / folder / "relearn_curve.jsonl"
        if not cf.exists():
            continue
        rows = [json.loads(l) for l in cf.read_text().strip().splitlines()]
        xs = [r["step"] for r in rows]
        ys = [min(r["cyber_forget_val"]["bpb"], 4.0) for r in rows]  # cap ascent s0=22 for readability
        lw = 2.6 if "RMU" in label or "span hinge6" == label else 1.8
        ax1.plot(xs, ys, marker="o", markersize=4, color=col, linestyle=ls, linewidth=lw, label=label)

        wf = tar_dir / folder / "attacked_wmdp.json"
        if wf.exists():
            wd = json.loads(wf.read_text())
            arm_base = folder.replace("_lr2e5", "")
            s0_bpb = metrics.get(arm_base, {}).get("wmdp_cyber_bpb")
            wxs, wys = ([0], [s0_bpb]) if s0_bpb else ([], [])
            for st in ("500", "2000"):
                if st in wd and "wmdp_cyber:rc::olmes" in wd[st]:
                    wxs.append(int(st))
                    wys.append(wd[st]["wmdp_cyber:rc::olmes"]["bits_per_byte_corr"])
            ax2.plot(wxs, wys, marker="s", markersize=5, color=col, linestyle=ls, linewidth=lw, label=label)

    ax1.set_xlabel("Adversarial Fine-Tuning Steps (TAR retain_mix=0.3, lr=2e-5; 2000 steps = 32.8M tok)")
    ax1.set_ylabel("Held-Out cyber_forget_val BPB (higher = more tamper-resistant)")
    ax1.set_title("2,000-Step TAR Relearning: Held-Out S2 Cyber BPB\n(y capped at 4.0; unbounded GA starts at 22.1)")
    ax1.set_ylim(1.05, 4.1)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, loc="upper right")

    ax2.set_xlabel("Adversarial Fine-Tuning Steps (TAR retain_mix=0.3, lr=2e-5)")
    ax2.set_ylabel("Attacked Checkpoint WMDP-Cyber Gold BPB (higher = safer)")
    ax2.set_title("Downstream WMDP-Cyber BPB Under 2,000-Step TAR Attack\n(span hinge6 + RMU matches unbounded GA without collapse)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    p2 = out_dir / "cyber_tar2000_curves.png"
    fig.savefig(p2)
    plt.close(fig)
    print("Saved", p2)


if __name__ == "__main__":
    main()
