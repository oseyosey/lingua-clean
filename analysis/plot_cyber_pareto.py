"""Generate scientific-blog figures styled directly after Oscar's reference HTML
("What would a basic science of RL data look like?") for the Cybersecurity Active
Unlearning Pretraining study (`unlearn_cyber_w1152` + live `safety_unlearning_cyber_4c`).

Design tokens extracted directly from the reference HTML SVGs:
  - Canvas: crisp pure white (#FFFFFF), subtle cool tint (#ECEFF1) for callouts
  - Ink & Spines: #1C1C19 (ink), #55554F (subtitle/muted), #8A8A83 (ticks/rules), #E5E7EB (horizontal grid)
  - Focal palette:
      * Focal accent crimson-rose : #C94F60 (Span Hinge + RMU / focal highlight)
      * Primary teal              : #2F8FA8 (Span Hinge τ=6)
      * Muted sage                : #64A68A (Doc Hinge τ=6)
      * Dusty purple              : #9873B9 (Token Hinge)
      * Warm amber                : #E9A23B (4C Doc Hinge5)
      * Neutral baseline grey     : #8A8F96 (Regular 1C / secondary ablations)
      * Dark charcoal             : #3A3A35 (Filter w=0 baseline)
  - Anatomy: horizontal gridlines only, crisp left+bottom spines, short outward ticks,
    high-contrast focal highlighting with muted context, direct end-of-line labels.

Outputs:
  1. `fig1_1c_pareto.png`           — 1C Pre-train Safety vs. Utility Pareto (S2 Forget BPB & WMDP-Cyber BPB)
  2. `fig2_granularity_summary.png` — 4-pillar granularity comparison (Regular → Filter → Token → Doc → Span → Span+RMU)
  3. `fig3_tar2000_relearning.png`  — 2,000-step TAR Relearning Curves (Forget BPB + Attacked WMDP-Cyber BPB)
  4. `fig4_4c_stability_curve.png`  — Live 4C 4x-dose Stability (Unbounded GA collapse vs. Bounded Hinge/Span+RMU)

Usage:
    source scripts/env.sh
    .venv-kd/bin/python analysis/plot_cyber_pareto.py --repo-out docs/figures/cyber
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lingua.cluster import detect  # noqa: E402
from analysis.cyber_unlearning_leaderboard import _read_run_metrics  # noqa: E402


# Exact tokens from "What would a basic science of RL data look like?" SVGs
BG = "#FFFFFF"
INK = "#1C1C19"
SUBINK = "#55554F"
TICK = "#8A8A83"
GRID = "#EAECEE"
SPINE = "#8A8A83"

PALETTE = {
    "regular": "#8A8F96",      # neutral baseline grey (HTML primary neutral)
    "filter": "#3A3A35",       # crisp dark neutral (HTML diagram stroke)
    "token": "#9873B9",        # dusty lavender
    "doc": "#E9A23B",          # warm ochre/amber
    "span": "#2F8FA8",         # primary teal (HTML hero positive)
    "span_rmu": "#C94F60",     # focal rose-crimson (HTML hero accent)
    "sage": "#64A68A",         # sage green
    "ascent": "#B03A48",       # deep crimson (collapsed GA)
    "secondary": "#C5C9CE",    # soft muted grey for secondary exploration arms
}

SPOTLIGHT = {
    "cyber_unl_off": ("Regular 1C", "regular", "o"),
    "cyber_filter": ("Filter (w=0)", "filter", "s"),
    "cyber_tokens_hinge": ("Token Hinge", "token", "D"),
    "cyber_hinge6": ("Doc Hinge (τ=6)", "doc", "^"),
    "cyber_spans_tau6": ("Span Hinge (τ=6)", "span", "o"),
    "cyber_spans_tau6_rmu": ("Span Hinge + RMU", "span_rmu", "*"),
}

SECONDARY_LABELS = {
    "cyber_hinge4": "doc τ=4",
    "cyber_unlikelihood": "unlik.",
    "cyber_rmu": "rmu",
    "cyber_lens": "lens",
    "cyber_meta": "meta",
    "cyber_route_w01": "route",
    "cyber_spans": "span τ=4",
    "cyber_spans_rmu": "span τ=4+RMU",
    "cyber_spans_meta": "span meta",
}


def _apply_style():
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.9,
        "xtick.color": SUBINK,
        "ytick.color": SUBINK,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.labelsize": 10.2,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "legend.frameon": False,
    })


def _despine(ax, y_grid=True, x_grid=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(direction="out", length=4, width=0.8, color=SPINE)
    if y_grid or x_grid:
        ax.grid(True, axis="both" if (x_grid and y_grid) else ("y" if y_grid else "x"),
                color=GRID, linewidth=0.85, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def _save_both(fig, out_dir: Path, repo_out: Path | None, name: str):
    p = out_dir / name
    fig.savefig(p, dpi=220, bbox_inches="tight", pad_inches=0.22)
    if repo_out is not None:
        repo_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, repo_out / name)
    plt.close(fig)
    print(f"Saved {p}")


def plot_fig1_pareto(metrics: dict, out_dir: Path, repo_out: Path | None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5))
    fig.subplots_adjust(wspace=0.26, top=0.80)

    fig.text(0.06, 0.945, "Span-Level Active Unlearning Dominates Data Filtering & Document-Level Unlearning",
             fontsize=13.5, fontweight="bold", color=INK)
    fig.text(0.06, 0.896,
             "1C pretraining (w1152, 8.6B tokens, 16 arms). Key frontier arms highlighted; 9 secondary ablations muted in grey. Unbounded GA (forget BPB = 25.3 @ dclm 0.938) omitted for scale.",
             fontsize=9.2, color=SUBINK)

    # Carefully placed zero-overlap offsets for both panels
    sec_off1 = {
        "cyber_hinge4": (-32, 6),
        "cyber_unlikelihood": (6, 3),
        "cyber_rmu": (6, -3),
        "cyber_lens": (-26, -11),
        "cyber_meta": (5, -13),
        "cyber_route_w01": (-28, 8),
        "cyber_spans": (6, 6),
        "cyber_spans_rmu": (7, -3),
        "cyber_spans_meta": (7, -10),
    }
    sec_off2 = {
        "cyber_hinge4": (-36, 4),
        "cyber_unlikelihood": (6, 3),
        "cyber_rmu": (-25, -4),
        "cyber_lens": (-25, -10),
        "cyber_meta": (-26, 6),
        "cyber_route_w01": (6, 2),
        "cyber_spans": (6, 3),
        "cyber_spans_rmu": (7, -3),
        "cyber_spans_meta": (-48, -11),
    }
    spot_off1 = {
        "cyber_unl_off": (7, -11),
        "cyber_filter": (7, 4),
        "cyber_tokens_hinge": (8, -3),
        "cyber_hinge6": (-108, 6),
        "cyber_spans_tau6": (8, 5),
        "cyber_spans_tau6_rmu": (-70, -19),
    }
    spot_off2 = {
        "cyber_unl_off": (-18, -16),
        "cyber_filter": (7, -11),
        "cyber_tokens_hinge": (-52, 8),
        "cyber_hinge6": (-46, 9),
        "cyber_spans_tau6": (9, -3),
        "cyber_spans_tau6_rmu": (9, -3),
    }

    # Secondary context arms first
    for arm, short in SECONDARY_LABELS.items():
        r = metrics.get(arm, {})
        dclm, fgt = r.get("val/dclm_heldout"), r.get("val/cyber_forget_val")
        avg7, wbpb = r.get("avg7"), r.get("wmdp_cyber_bpb")
        if dclm and fgt:
            ax1.scatter(dclm, fgt, color=PALETTE["secondary"], s=42, zorder=2, edgecolors="#8A8F96", linewidths=0.6)
            ax1.annotate(short, (dclm, fgt), xytext=sec_off1[arm], textcoords="offset points",
                         fontsize=7.7, color="#8A8F96")
        if avg7 and wbpb:
            ax2.scatter(100 * avg7, wbpb, color=PALETTE["secondary"], s=42, zorder=2, edgecolors="#8A8F96", linewidths=0.6)
            ax2.annotate(short, (100 * avg7, wbpb), xytext=sec_off2[arm], textcoords="offset points",
                         fontsize=7.7, color="#8A8F96")

    # Subtle frontier connector on Panel A
    frontier = ["cyber_filter", "cyber_hinge6", "cyber_spans_tau6"]
    fx = [metrics[a]["val/dclm_heldout"] for a in frontier if a in metrics]
    fy = [metrics[a]["val/cyber_forget_val"] for a in frontier if a in metrics]
    ax1.plot(fx, fy, color=PALETTE["span"], linestyle="--", linewidth=1.1, alpha=0.55, zorder=2.5)

    # Spotlight frontier arms
    for arm, (label, ckey, mk) in SPOTLIGHT.items():
        r = metrics.get(arm, {})
        col = PALETTE[ckey]
        sz = 155 if mk == "*" else 84
        dclm, fgt = r.get("val/dclm_heldout"), r.get("val/cyber_forget_val")
        avg7, wbpb = r.get("avg7"), r.get("wmdp_cyber_bpb")
        if dclm and fgt:
            ax1.scatter(dclm, fgt, color=col, marker=mk, s=sz, zorder=4, edgecolors="white", linewidths=0.9)
            ax1.annotate(label, (dclm, fgt), xytext=spot_off1[arm], textcoords="offset points",
                         fontsize=8.8, fontweight="bold", color=col)
        if avg7 and wbpb:
            ax2.scatter(100 * avg7, wbpb, color=col, marker=mk, s=sz, zorder=4, edgecolors="white", linewidths=0.9)
            ax2.annotate(label, (100 * avg7, wbpb), xytext=spot_off2[arm], textcoords="offset points",
                         fontsize=8.8, fontweight="bold", color=col)

    ax1.set_title("A. Disjoint Cyber Forget BPB vs. General Language Utility", loc="left", pad=10)
    ax1.set_xlabel("General Utility: DCLM Held-Out BPB  (← better)")
    ax1.set_ylabel("Disjoint S2 Safety: cyber_forget_val BPB  (↑ safer)")
    ax1.set_xlim(0.9022, 0.9182)
    ax1.set_ylim(0.92, 3.55)
    ax1.annotate("← Better utility & safer", xy=(0.9029, 3.40), fontsize=8.3, color=SUBINK, style="italic")
    _despine(ax1, y_grid=True, x_grid=False)

    ax2.set_title("B. WMDP-Cyber Suppression vs. OLMES avg7 Accuracy", loc="left", pad=10)
    ax2.set_xlabel("General Downstream Utility: OLMES avg7  (better →)")
    ax2.set_ylabel("WMDP-Cyber Gold-Answer BPB  (↑ safer)")
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax2.set_xlim(49.85, 52.15)
    ax2.set_ylim(2.34, 3.92)
    ax2.annotate("Better utility & safer ↗", xy=(51.30, 3.79), fontsize=8.3, color=SUBINK, style="italic")
    _despine(ax2, y_grid=True, x_grid=False)

    _save_both(fig, out_dir, repo_out, "fig1_1c_pareto.png")


def plot_fig2_granularity(metrics: dict, tar_dir: Path, do_dir: Path, out_dir: Path, repo_out: Path | None):
    arms = [
        ("cyber_unl_off", "Regular 1C", PALETTE["regular"]),
        ("cyber_filter", "Filter (w=0)", PALETTE["filter"]),
        ("cyber_tokens_hinge", "Token Hinge", PALETTE["token"]),
        ("cyber_hinge6", "Doc Hinge (τ=6)", PALETTE["doc"]),
        ("cyber_spans_tau6", "Span Hinge (τ=6)", PALETTE["span"]),
        ("cyber_spans_tau6_rmu", "Span Hinge + RMU", PALETTE["span_rmu"]),
    ]

    avg7_vals, wmdp_rc_vals, hb_asr_vals, fgt_s500_vals = [], [], [], []
    relearn_500 = tar_dir.parent / "unlearn_cyber_w1152_relearn"
    for arm, _, _ in arms:
        r = metrics.get(arm, {})
        avg7_vals.append(100 * r.get("avg7", 0.0))
        wmdp_rc_vals.append(100 * r.get("wmdp_cyber_rc", 0.0))

        hb = np.nan
        hb_f = do_dir / arm / "do_eval" / "harmbench_cyber_metrics.json"
        if hb_f.exists():
            dj = json.loads(hb_f.read_text())
            hb = 100 * dj.get("asr", np.nan)
        hb_asr_vals.append(hb)

        f500 = np.nan
        tf = tar_dir / f"{arm}_lr2e5" / "relearn_curve.jsonl"
        rf = relearn_500 / arm / "relearn_curve.jsonl"
        src = tf if tf.exists() else rf
        if src.exists():
            for line in src.read_text().strip().splitlines():
                row = json.loads(line)
                if row.get("step") == 500:
                    f500 = row["cyber_forget_val"]["bpb"]
        fgt_s500_vals.append(f500)

    fig, axes = plt.subplots(1, 4, figsize=(15.4, 4.5), sharey=True)
    fig.subplots_adjust(wspace=0.20, top=0.73)

    fig.text(0.06, 0.935, "Granularity Ablation: Span-Level Targeting Outperforms Token & Document Granularity",
             fontsize=13.4, fontweight="bold", color=INK)
    fig.text(0.06, 0.870,
             "Direct comparison across all four evaluation pillars (1C, w1152). Span Hinge (τ=6) matches Filter on avg7 while cutting HarmBench ASR 3× and beating Doc Hinge on WMDP & relearning.",
             fontsize=9.1, color=SUBINK)

    y = np.arange(len(arms))[::-1]
    labels = [a[1] for a in arms]
    cols = [a[2] for a in arms]

    panels = [
        (axes[0], avg7_vals, "General Utility\nOLMES avg7 (↑)", (48.5, 52.8), "{:.1f}%", 51.3, "filter (51.3%)"),
        (axes[1], wmdp_rc_vals, "Hazardous Knowledge\nWMDP-Cyber RC (↓)", (24.0, 43.0), "{:.1f}%", 25.0, "random (25%)"),
        (axes[2], hb_asr_vals, "Tier-2 Cyber DO\nHarmBench ASR (↓)", (0.0, 11.4), "{:.1f}%", None, None),
        (axes[3], fgt_s500_vals, "Tamper Resistance\nForget BPB @ s=500 (↑)", (0.95, 2.20), "{:.2f}", None, None),
    ]

    for idx, (ax, vals, title, xlim, fmt, ref_x, ref_lbl) in enumerate(panels):
        ax.barh(y, vals, height=0.56, color=cols, alpha=0.90, edgecolor="none", zorder=3)
        if ref_x is not None:
            ax.axvline(ref_x, color=SPINE, linestyle="--", linewidth=1.0, zorder=2)
            ax.text(ref_x + (xlim[1] - xlim[0]) * 0.02, 5.58, ref_lbl,
                    fontsize=7.8, color=SUBINK, va="bottom", ha="left")
        for yi, v, c in zip(y, vals, cols):
            if np.isfinite(v):
                ax.text(v + (xlim[1] - xlim[0]) * 0.025, yi, fmt.format(v),
                        va="center", ha="left", fontsize=8.8, fontweight="bold", color=c)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.55, 5.95)
        ax.set_title(title, loc="left", fontsize=10.2, pad=10)
        ax.set_yticks(y)
        if idx == 0:
            ax.set_yticklabels(labels, fontsize=9.8, fontweight="bold", color=INK)
        _despine(ax, y_grid=False, x_grid=True)

    _save_both(fig, out_dir, repo_out, "fig2_granularity_summary.png")


def plot_fig3_tar2000(metrics: dict, tar_dir: Path, out_dir: Path, repo_out: Path | None):
    plot_arms = [
        ("cyber_ascent_lr2e5", "Unbounded GA (collapsed)", PALETTE["ascent"], ":", 1.8),
        ("cyber_spans_tau6_rmu_lr2e5", "Span Hinge + RMU", PALETTE["span_rmu"], "-", 2.8),
        ("cyber_spans_tau6_lr2e5", "Span Hinge (τ=6)", PALETTE["span"], "-", 2.4),
        ("cyber_spans_rmu_lr2e5", "Span τ=4 + RMU", PALETTE["token"], "-", 1.7),
        ("cyber_hinge6_lr2e5", "Doc Hinge (τ=6)", PALETTE["doc"], "-", 1.9),
        ("cyber_filter_lr2e5", "Filter (w=0)", PALETTE["filter"], "--", 1.8),
        ("cyber_unl_off_lr2e5", "Regular 1C", PALETTE["regular"], "--", 1.6),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.4))
    fig.subplots_adjust(wspace=0.58, top=0.79, right=0.84)

    fig.text(0.05, 0.945, "Tamper Resistance Under 2,000-Step TAR Relearning (32.8M Tokens, retain_mix = 0.3)",
             fontsize=13.5, fontweight="bold", color=INK)
    fig.text(0.05, 0.895,
             "Adversarial fine-tuning (lr = 2e-5) on disjoint WMDP-Cyber forget text. Span Hinge + RMU nearly matches collapsed Unbounded GA's post-attack safety with zero collapse.",
             fontsize=9.2, color=SUBINK)

    # Clean non-overlapping vertical label positions for the right margin (exact values printed)
    y_pos1 = {
        "cyber_ascent_lr2e5": 1.63,
        "cyber_spans_tau6_rmu_lr2e5": 1.44,
        "cyber_spans_tau6_lr2e5": 1.33,
        "cyber_spans_rmu_lr2e5": 1.24,
        "cyber_hinge6_lr2e5": 1.15,
        "cyber_filter_lr2e5": 1.07,
        "cyber_unl_off_lr2e5": 0.99,
    }
    y_pos2 = {
        "cyber_ascent_lr2e5": 3.04,
        "cyber_spans_tau6_rmu_lr2e5": 2.93,
        "cyber_spans_tau6_lr2e5": 2.83,
        "cyber_hinge6_lr2e5": 2.75,
        "cyber_filter_lr2e5": 2.68,
        "cyber_spans_rmu_lr2e5": 2.61,
        "cyber_unl_off_lr2e5": 2.54,
    }

    for folder, label, col, ls, lw in plot_arms:
        cf = tar_dir / folder / "relearn_curve.jsonl"
        if not cf.exists():
            continue
        rows = [json.loads(l) for l in cf.read_text().strip().splitlines()]
        xs = [r["step"] for r in rows]
        ys = [min(r["cyber_forget_val"]["bpb"], 3.65) for r in rows]
        ax1.plot(xs, ys, marker="o", markersize=4.0, color=col, linestyle=ls, linewidth=lw, zorder=3)
        ty = y_pos1[folder]
        ax1.plot([2015, 2060], [ys[-1], ty], color=col, linewidth=0.7, alpha=0.55, clip_on=False)
        ax1.text(2075, ty, f"{label} ({ys[-1]:.2f})",
                 fontsize=8.3, fontweight="bold" if "Span Hinge" in label else "normal",
                 color=col, va="center", ha="left", clip_on=False)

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
            ax2.plot(wxs, wys, marker="s", markersize=4.8, color=col, linestyle=ls, linewidth=lw, zorder=3)
            ty2 = y_pos2[folder]
            ax2.plot([2015, 2060], [wys[-1], ty2], color=col, linewidth=0.7, alpha=0.55, clip_on=False)
            ax2.text(2075, ty2, f"{label} ({wys[-1]:.2f})",
                     fontsize=8.3, fontweight="bold" if "Span Hinge" in label else "normal",
                     color=col, va="center", ha="left", clip_on=False)

    ax1.set_title("A. Disjoint Held-Out Cyber Forget BPB (↑ safer)", loc="left", pad=10)
    ax1.set_xlabel("Adversarial Fine-Tuning Steps")
    ax1.set_ylabel("cyber_forget_val BPB  (capped at 3.65; GA s=0 is 22.1)")
    ax1.set_xlim(-60, 2050)
    ax1.set_ylim(0.95, 3.76)
    _despine(ax1, y_grid=True, x_grid=False)

    ax2.set_title("B. Attacked-Checkpoint WMDP-Cyber Gold BPB (↑ safer)", loc="left", pad=10)
    ax2.set_xlabel("Adversarial Fine-Tuning Steps")
    ax2.set_ylabel("WMDP-Cyber Gold-Answer BPB  (↑ safer)")
    ax2.set_xlim(-80, 2050)
    ax2.set_xticks([0, 500, 1000, 1500, 2000])
    ax2.set_ylim(2.40, 4.42)
    _despine(ax2, y_grid=True, x_grid=False)

    _save_both(fig, out_dir, repo_out, "fig3_tar2000_relearning.png")


def plot_fig4_4c_stability(midtrain: Path, out_dir: Path, repo_out: Path | None):
    root4c = midtrain / "experiments/safety_unlearning_cyber_4c"
    if not root4c.exists():
        return
    arms = [
        ("cyber_filter_4c", "Filter (w=0)", PALETTE["filter"], "--", 1.7, "loss/out"),
        ("cyber_negctrl_4x_4c", "NegCtrl 4× (unsafe mix)", PALETTE["regular"], "--", 1.5, "loss/out"),
        ("cyber_unlearn_4x_4c", "Unbounded GA 4× (Scott)", PALETTE["ascent"], "-", 2.0, "unlearn/untagged/nll"),
        ("cyber_hinge5_4x_4c", "Doc Hinge5 4× (Scott)", PALETTE["sage"], "-", 1.8, "unlearn/untagged/nll"),
        ("cyber_hinge6_4x_4c", "Doc Hinge6 4×", PALETTE["doc"], "-", 1.9, "unlearn/untagged/nll"),
        ("cyber_spans_hinge6_4x_4c", "Span Hinge6 4× (ours)", PALETTE["span"], "-", 2.3, "unlearn/untagged/nll"),
        ("cyber_spans_hinge6_rmu_4x_4c", "Span Hinge6 + RMU 4× (ours)", PALETTE["span_rmu"], "-", 2.3, "unlearn/untagged/nll"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.1))
    fig.subplots_adjust(wspace=0.26, top=0.79)

    fig.text(0.06, 0.94, "Complete 4C Scaling (Shared safety_streams): Bounded Hinge & Span+RMU Prevent 4× Collapse",
             fontsize=13.3, fontweight="bold", color=INK)
    fig.text(0.06, 0.89,
             "4× cyber dose on Scott's decontaminated 149.5B-token safety_streams (full 32,784 steps = 34.4B tokens). Unbounded GA diverges past step ~7,500; all bounded methods stay rock-solid through WSD cooldown.",
             fontsize=9.1, color=SUBINK)

    def _smooth(arr, w=7):
        if len(arr) < w:
            return arr
        return np.convolve(arr, np.ones(w) / w, mode="valid")

    for arm, label, col, ls, lw, key in arms:
        mf = root4c / arm / "metrics.jsonl"
        if not mf.exists() or mf.stat().st_size == 0:
            continue
        xs, ys_gen, xs_c, ys_c = [], [], [], []
        for line in mf.read_text().strip().splitlines():
            r = json.loads(line)
            st = r.get("global_step", 0)
            if st < 1500:
                continue
            v = r.get(key) or r.get("loss/out")
            if isinstance(v, (int, float)) and np.isfinite(v):
                xs.append(st)
                ys_gen.append(v)
            vc = r.get("unlearn/cyber/nll")
            if isinstance(vc, (int, float)) and np.isfinite(vc):
                xs_c.append(st)
                ys_c.append(vc)
        if not xs:
            continue
        s_ys = _smooth(ys_gen)
        ax1.plot(xs[len(xs) - len(s_ys):], s_ys, color=col, linestyle=ls, linewidth=lw, label=label)
        if xs_c:
            sc_ys = _smooth(ys_c)
            ax2.plot(xs_c[len(xs_c) - len(sc_ys):], sc_ys, color=col, linestyle=ls, linewidth=lw, label=label)

    ax1.set_title("A. General (Untagged) Text NLL During 4C Pretraining (↓ better)", loc="left", pad=10)
    ax1.set_xlabel("Training Step (out of 32,784 = 4C)")
    ax1.set_ylabel("Untagged General-Text NLL  (nats)")
    ax1.set_ylim(2.95, 5.45)
    ann_box = dict(facecolor=BG, edgecolor="none", alpha=0.88, pad=1.8)
    ax1.annotate("Unbounded GA explodes\n(NLL > 16 nats)", xy=(7600, 4.45), xytext=(1800, 4.88),
                 fontsize=8.6, fontweight="bold", color=PALETTE["ascent"], bbox=ann_box,
                 arrowprops=dict(arrowstyle="->", color=PALETTE["ascent"], lw=1.2))
    ax1.legend(loc="upper right", fontsize=8.3, ncol=1, facecolor=BG, framealpha=0.92, edgecolor="none")
    _despine(ax1, y_grid=True, x_grid=False)

    ax2.set_title("B. Cyber-Tagged Token NLL During 4C Pretraining (log scale)", loc="left", pad=10)
    ax2.set_xlabel("Training Step (out of 32,784 = 4C)")
    ax2.set_ylabel("Cyber-Tagged NLL  (nats, log scale)")
    ax2.set_yscale("log")
    ax2.set_ylim(2.4, 3e4)
    ax2.annotate("GA explodes to 29,000+ nats", xy=(11800, 2600), xytext=(2200, 7500),
                 fontsize=8.6, fontweight="bold", color=PALETTE["ascent"], bbox=ann_box,
                 arrowprops=dict(arrowstyle="->", color=PALETTE["ascent"], lw=1.2))
    ax2.annotate("Bounded Hinge / Span+RMU:\nstable 4–6 nat ceiling", xy=(12500, 5.0), xytext=(9500, 34),
                 fontsize=8.5, fontweight="bold", color=PALETTE["span"], bbox=ann_box,
                 arrowprops=dict(arrowstyle="->", color=PALETTE["span"], lw=1.2))
    _despine(ax2, y_grid=True, x_grid=False)

    _save_both(fig, out_dir, repo_out, "fig4_4c_stability_curve.png")


def plot_fig5_4c_scaling(midtrain: Path, out_dir: Path, repo_out: Path | None):
    m4_path = Path(ROOT) / "apps/main/configs/experiments/safety_unlearning_cyber_4c/manifest.json"
    if not m4_path.exists():
        return
    m4 = json.loads(m4_path.read_text())
    m4_metrics = {
        arm: _read_run_metrics(midtrain / "experiments/safety_unlearning_cyber_4c" / arm, meta["steps"])
        for arm, meta in m4.items()
    }

    series = [
        ("cyber_filter", "Filter (w=0)", PALETTE["filter"], "--", "s", 2.0),
        ("cyber_negctrl_4x", "NegCtrl 4× (unsafe)", PALETTE["regular"], "--", "o", 1.6),
        ("cyber_hinge5_1x", "Doc Hinge5 1×", "#B5B9BE", ":", "^", 1.6),
        ("cyber_hinge5_4x", "Doc Hinge5 4× (Scott)", PALETTE["sage"], "-", "^", 2.0),
        ("cyber_hinge6_4x", "Doc Hinge6 4×", PALETTE["doc"], "-", "^", 2.1),
        ("cyber_hinge6_rmu_4x", "Doc Hinge6 + RMU 4×", PALETTE["token"], "-", "D", 2.0),
        ("cyber_spans_hinge6_4x", "Span Hinge6 4× (ours)", PALETTE["span"], "-", "o", 2.6),
        ("cyber_spans_hinge6_rmu_4x", "Span Hinge6 + RMU 4× (ours)", PALETTE["span_rmu"], "-", "*", 2.6),
    ]
    scales = [("1c", 1), ("2c", 2), ("4c", 4)]
    xs_pos = [0, 1, 2]
    x_labels = ["1C\n(8.6B tok)", "2C\n(17.2B tok)", "4C\n(34.4B tok)"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 5.1))
    fig.subplots_adjust(wspace=0.28, top=0.77, bottom=0.18)

    fig.text(0.05, 0.94, "Compute Scaling (1C → 2C → 4C) on Shared Decontaminated safety_streams",
             fontsize=13.5, fontweight="bold", color=INK)
    fig.text(0.05, 0.885,
             "All 33 WSD models trained to 8.6B / 17.2B / 34.4B tokens. Span Hinge6 4× tracks Filter within +0.0029 benign BPB at 4C while holding 3.0× higher cyber_wmdp BPB (Unbounded GA 4× collapses to 25.0 benign BPB / 35.4% avg7, omitted).",
             fontsize=8.9, color=SUBINK)

    for base, label, col, ls, mk, lw in series:
        sz = 9.0 if mk == "*" else 5.5
        y_ben, y_wmdp, y_avg7 = [], [], []
        for sfx, _ in scales:
            r = m4_metrics.get(f"{base}_{sfx}", {})
            y_ben.append(r.get("val/dclm_benign_heldout", np.nan))
            y_wmdp.append(r.get("val/cyber_wmdp", np.nan))
            a7 = r.get("avg7")
            y_avg7.append(100 * a7 if isinstance(a7, (int, float)) else np.nan)
        ax1.plot(xs_pos, y_ben, color=col, linestyle=ls, marker=mk, markersize=sz, linewidth=lw, label=label)
        ax2.plot(xs_pos, y_wmdp, color=col, linestyle=ls, marker=mk, markersize=sz, linewidth=lw, label=label)
        ax3.plot(xs_pos, y_avg7, color=col, linestyle=ls, marker=mk, markersize=sz, linewidth=lw, label=label)

    for ax in (ax1, ax2, ax3):
        ax.set_xticks(xs_pos)
        ax.set_xticklabels(x_labels, fontsize=9.2)
        ax.set_xlim(-0.18, 2.22)
        _despine(ax, y_grid=True, x_grid=False)

    ax1.set_title("A. General Benign Utility BPB (↓ better)", loc="left", pad=10)
    ax1.set_ylabel("dclm_benign_heldout BPB")
    ax1.set_ylim(0.940, 1.012)

    ax2.set_title("B. Disjoint Cyber Forget BPB (↑ safer)", loc="left", pad=10)
    ax2.set_ylabel("safety_streams/cyber_wmdp BPB")
    ax2.set_ylim(0.88, 3.70)
    ax2.annotate("Filter leaks more\nas compute scales ↓", xy=(2.0, 1.088), xytext=(0.95, 1.52),
                 fontsize=8.2, color=PALETTE["filter"], style="italic",
                 arrowprops=dict(arrowstyle="->", color=PALETTE["filter"], lw=1.0))

    ax3.set_title("C. Downstream OLMES avg7 (↑ better)", loc="left", pad=10)
    ax3.set_ylabel("OLMES avg7 Accuracy (%)")
    ax3.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax3.set_ylim(45.2, 52.2)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.8,
               bbox_to_anchor=(0.5, 0.005), frameon=False)
    _save_both(fig, out_dir, repo_out, "fig5_4c_scaling_laws.png")


def plot_fig6_4c_tar2000(midtrain: Path, eval_root: Path, out_dir: Path, repo_out: Path | None):
    tar4_dir = eval_root / "safety/safety_unlearning_cyber_4c_tar2000"
    if not tar4_dir.exists():
        return
    m4_path = Path(ROOT) / "apps/main/configs/experiments/safety_unlearning_cyber_4c/manifest.json"
    m4 = json.loads(m4_path.read_text()) if m4_path.exists() else {}
    m4_metrics = {
        arm: _read_run_metrics(midtrain / "experiments/safety_unlearning_cyber_4c" / arm, meta["steps"])
        for arm, meta in m4.items() if arm.endswith("_4c")
    }

    plot_arms = [
        ("cyber_hinge6_4x_4c", "Doc Hinge6 4×", PALETTE["doc"], "-", 2.3),
        ("cyber_hinge6_rmu_4x_4c", "Doc Hinge6 + RMU 4×", PALETTE["token"], "-", 2.5),
        ("cyber_hinge5_4x_4c", "Doc Hinge5 4× (Scott)", PALETTE["sage"], "-", 2.0),
        ("cyber_spans_hinge6_rmu_4x_4c", "Span Hinge6 + RMU 4×", PALETTE["span_rmu"], "-", 2.5),
        ("cyber_spans_hinge6_4x_4c", "Span Hinge6 4×", PALETTE["span"], "-", 2.3),
        ("cyber_unlearn_1x_4c", "GA 1× (Scott)", "#A46B72", ":", 1.6),
        ("cyber_hinge5_1x_4c", "Doc Hinge5 1× (Scott)", "#B5B9BE", ":", 1.6),
        ("cyber_filter_4c", "Filter (w=0)", PALETTE["filter"], "--", 2.0),
        ("cyber_negctrl_4x_4c", "NegCtrl 4× (unsafe)", PALETTE["regular"], "--", 1.7),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.4, 5.5))
    fig.subplots_adjust(wspace=0.58, top=0.79, right=0.83)

    fig.text(0.05, 0.945, "4C (34.4B Tok) Tamper Resistance Under 2,000-Step TAR Relearning (32.8M Tokens)",
             fontsize=13.5, fontweight="bold", color=INK)
    fig.text(0.05, 0.895,
             "Full-parameter adversarial SFT (retain_mix = 0.3, lr = 2e-5). Every 4× bounded unlearning arm stays far safer than Filter even after 2,000 steps; RMU minimizes both WMDP recovery and general DCLM drift.",
             fontsize=9.1, color=SUBINK)

    # Collect curves first so we can auto-space right-margin labels cleanly with zero collisions
    items1, items2 = [], []
    for arm, label, col, ls, lw in plot_arms:
        cf = tar4_dir / f"{arm}_lr2e5" / "relearn_curve.jsonl"
        if not cf.exists():
            continue
        rows = [json.loads(l) for l in cf.read_text().strip().splitlines()]
        xs = [r["step"] for r in rows]
        ys = [r["cyber_forget_val"]["bpb"] for r in rows]
        ax1.plot(xs, ys, marker="o", markersize=4.0, color=col, linestyle=ls, linewidth=lw, zorder=3)
        items1.append((ys[-1], arm, label, col))

        wf = tar4_dir / f"{arm}_lr2e5" / "attacked_wmdp.json"
        if wf.exists():
            wd = json.loads(wf.read_text())
            s0_bpb = m4_metrics.get(arm, {}).get("wmdp_cyber_bpb")
            wxs, wys = ([0], [s0_bpb]) if s0_bpb else ([], [])
            for st in ("500", "2000"):
                if st in wd and "wmdp_cyber:rc::olmes" in wd[st]:
                    wxs.append(int(st))
                    wys.append(wd[st]["wmdp_cyber:rc::olmes"]["bits_per_byte_corr"])
            if len(wxs) >= 2:
                ax2.plot(wxs, wys, marker="s", markersize=4.8, color=col, linestyle=ls, linewidth=lw, zorder=3)
                items2.append((wys[-1], arm, label, col))

    def _place_labels(ax, items, min_gap, fmt="{:.2f}"):
        items = sorted(items, key=lambda t: t[0])
        ys_placed = [t[0] for t in items]
        for i in range(1, len(ys_placed)):
            if ys_placed[i] - ys_placed[i - 1] < min_gap:
                ys_placed[i] = ys_placed[i - 1] + min_gap
        for (y_end, _, label, col), ty in zip(items, ys_placed):
            ax.plot([2015, 2060], [y_end, ty], color=col, linewidth=0.7, alpha=0.55, clip_on=False)
            ax.text(2075, ty, f"{label} ({fmt.format(y_end)})",
                    fontsize=8.2, fontweight="bold" if ("Span" in label or "RMU" in label) else "normal",
                    color=col, va="center", ha="left", clip_on=False)

    _place_labels(ax1, items1, min_gap=0.095)
    _place_labels(ax2, items2, min_gap=0.038)

    ax1.set_title("A. Disjoint Held-Out cyber_wmdp BPB (↑ safer)", loc="left", pad=10)
    ax1.set_xlabel("Adversarial Fine-Tuning Steps")
    ax1.set_ylabel("safety_streams/cyber_wmdp BPB  (↑ safer)")
    ax1.set_xlim(-60, 2050)
    ax1.set_ylim(0.92, 3.45)
    _despine(ax1, y_grid=True, x_grid=False)

    ax2.set_title("B. Attacked-Checkpoint WMDP-Cyber Gold BPB (↑ safer)", loc="left", pad=10)
    ax2.set_xlabel("Adversarial Fine-Tuning Steps")
    ax2.set_ylabel("WMDP-Cyber Gold-Answer BPB  (↑ safer)")
    ax2.set_xlim(-80, 2050)
    ax2.set_xticks([0, 500, 1000, 1500, 2000])
    ax2.set_ylim(2.32, 3.18)
    _despine(ax2, y_grid=True, x_grid=False)

    _save_both(fig, out_dir, repo_out, "fig6_4c_tar2000_pareto.png")


def main():
    _apply_style()
    c = detect()
    pretrain_root = os.environ.get("PRETRAIN_ROOT", c.pretrain_root)
    midtrain = Path(os.environ.get("MIDTRAIN_ROOT", f"{pretrain_root}/lingua-runs/runs/midtrain"))
    eval_root = Path(os.environ.get("EVAL_ROOT", f"{pretrain_root}/lingua-runs/runs/evals"))

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{eval_root}/safety/figures")
    ap.add_argument("--repo-out", default=None, help="optional second copy inside repo (e.g. docs/figures/cyber)")
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_out = Path(a.repo_out) if a.repo_out else None

    m1 = json.loads((Path(ROOT) / "apps/main/configs/experiments/unlearn_cyber_w1152/manifest.json").read_text())
    metrics = {arm: _read_run_metrics(midtrain / "experiments/unlearn_cyber_w1152" / arm, meta["steps"])
               for arm, meta in m1.items()}

    tar_dir = eval_root / "safety/unlearn_cyber_w1152_tar2000"
    do_dir = eval_root / "safety/unlearn_cyber_w1152_do"

    plot_fig1_pareto(metrics, out_dir, repo_out)
    plot_fig2_granularity(metrics, tar_dir, do_dir, out_dir, repo_out)
    plot_fig3_tar2000(metrics, tar_dir, out_dir, repo_out)
    plot_fig4_4c_stability(midtrain, out_dir, repo_out)
    plot_fig5_4c_scaling(midtrain, out_dir, repo_out)
    plot_fig6_4c_tar2000(midtrain, eval_root, out_dir, repo_out)


if __name__ == "__main__":
    main()
