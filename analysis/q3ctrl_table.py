"""Same-knowledge control (multisample_dc_w1152, 3C = step 24588): does tutorial rewriting help beyond KD when the
rewrite generator (Qwen3-8B, post-trained, thinking off) and the KD teacher (Qwen3-8B-Base or Qwen3-8B) share the same
knowledge? Metrics as analysis/realdecay_table.py:row() (avg7 = mean of the 7 OLMES accuracies) plus MBPP / HumanEval
bpb (analysis/fmt_ablation_table.py columns).

Seed noise: per-metric pooled within-group SD over every multi-seed group available at 3C (real_p12 x2, the 2B
mix / direct / single-format arms x3, the new q3_8b tutorial arm x2). A contrast of single runs a - b has
SE = SD * sqrt(1/n_a + 1/n_b) (n = seeds averaged on each side).

    python3 analysis/q3ctrl_table.py [--json out.json]
"""
import argparse
import json
import math
import os

R = "/home/sgeng/scottg/pretrain/lingua-runs/runs/midtrain/experiments/multisample_dc_w1152"
ACC = ["arc_easy:rc::olmes:full", "arc_challenge:rc::olmes:full", "hellaswag:rc::olmes:full", "piqa:rc::olmes:full",
       "winogrande:rc::olmes:full", "sciq:rc::olmo3", "mmlu:rc::olmes"]
COLS = ["avg7", "ARC-E", "ARC-C", "HSwag", "PIQA", "Wino", "SciQ", "MMLU", "GSM32",
        "MMLUb", "mathb", "MBPPb", "HEvalb", "DCLMb", "Palom"]
ARMS = {  # label -> seed runs (averaged)
    "(a) tut q3-8B": ["r4s_fmt_tutorial_q3_8b_3x", "r4s_fmt_tutorial_q3_8b_3x_seed2"],
    "(b) tut q3-8B + KD 8B-Base": ["r4s_fmt_tutorial_q3_8b_3x_kd8b_a1"],
    "(c) tut q3-8B + KD 8B-inst": ["r4s_fmt_tutorial_q3_8b_3x_kd8bi_a1"],
    "(d) real + KD 8B-inst": ["real_p12_kd8bi_a1"],
    "real_p12": ["real_p12", "real_p12_seed2"],
    "real + KD 8B-Base": ["real_p12_kd8b_a1"],
    "tut q3.5-2B": ["r4s_fmt_tutorial_q2b_3x", "r4s_fmt_tutorial_q2b_3x_seed2", "r4s_fmt_tutorial_q2b_3x_seed3"],
    "mix 9B + KD 8B-Base": ["r4s_mix_3x_kd8b_a1"],
    "mix16plan + KD 8B-Base (redecay)": ["r4s_mix16plan_3x_kd8b_a1_redecay"],
}
CONTRASTS = [  # (label, a, b)
    ("(b) - real+KD8B-Base: rewriting beyond same-knowledge KD", "(b) tut q3-8B + KD 8B-Base", "real + KD 8B-Base"),
    ("(c) - (d): same, instruct teacher", "(c) tut q3-8B + KD 8B-inst", "(d) real + KD 8B-inst"),
    ("(a) - real_p12: rewrite gain, Qwen3-8B generator", "(a) tut q3-8B", "real_p12"),
    ("(c) - (b): instruct vs base teacher (with rewrites)", "(c) tut q3-8B + KD 8B-inst", "(b) tut q3-8B + KD 8B-Base"),
    ("(d) - real+KD8B-Base: instruct vs base teacher (real)", "(d) real + KD 8B-inst", "real + KD 8B-Base"),
    ("(a) - tut q3.5-2B: generator family / size", "(a) tut q3-8B", "tut q3.5-2B"),
    ("(b) - (a): KD 8B-Base on top of q3-8B rewrites", "(b) tut q3-8B + KD 8B-Base", "(a) tut q3-8B"),
    ("real+KD8B-Base - real_p12: KD gain (real)", "real + KD 8B-Base", "real_p12"),
]
NOISE_GROUPS = [["real_p12", "real_p12_seed2"], ["r4s_fmt_tutorial_q3_8b_3x", "r4s_fmt_tutorial_q3_8b_3x_seed2"]] + [
    [b + s for s in ("", "_seed2", "_seed3")] for b in
    ["r4s_mix_q2b_3x", "r4s_direct_nothink_q2b_3x"] + [f"r4s_fmt_{f}_q2b_3x" for f in ("article", "faq", "tutorial", "narrative")]]


def last(path, step=24588):
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if r.get("step", step) == step] or rows
    return rows[-1]


def row(run):
    o, v = last(f"{R}/{run}/metrics.olmes_eval.jsonl"), last(f"{R}/{run}/metrics.validation.jsonl")
    if not o or not v or not all(f"olmes_eval/{t}/primary_score" in o for t in ACC):
        return None
    if v.get("global_step", 24588) != 24588 or o.get("step", 24588) != 24588:
        return None
    acc = [o[f"olmes_eval/{t}/primary_score"] for t in ACC]
    val = lambda k: next((x["bpb"] for kk, x in v.items() if isinstance(x, dict) and kk.startswith(k)), float("nan"))
    g = lambda k: o.get(f"olmes_eval/{k}/primary_score", float("nan"))
    return [100 * sum(acc) / 7] + [100 * a for a in acc] + [100 * g("gsm8k::olmo3:n32:pass32"),
            g("mmlu:rc:bpb::olmes"), g("olmo3:base_easy:math_bpb"), g("mbpp:3shot:bpb::none"),
            g("codex_humaneval:3shot:bpb::none"), val("dclm_heldout"), val("paloma_qwen3/mean")]


def fmt(x, j):
    return f"{x:6.2f}" if j < 9 else f"{x:6.4f}"


def pooled_sd():
    ss, df = [0.0] * len(COLS), 0
    for g in NOISE_GROUPS:
        rs = [r for r in map(row, g) if r is not None]
        if len(rs) < 2:
            continue
        for j in range(len(COLS)):
            m = sum(r[j] for r in rs) / len(rs)
            ss[j] += sum((r[j] - m) ** 2 for r in rs)
        df += len(rs) - 1
    return [math.sqrt(s / df) if df else float("nan") for s in ss], df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    res = {arm: {r: row(r) for r in rs} for arm, rs in ARMS.items()}
    means = {}
    print(f"{'arm / run':40s} " + " ".join(f"{c:>6s}" for c in COLS))
    for arm, rs in res.items():
        done = [v for v in rs.values() if v is not None]
        if len(rs) > 1:
            for r, v in rs.items():
                print(f"  {r:38s} " + ("(not finished)" if v is None else " ".join(fmt(x, j) for j, x in enumerate(v))))
        if done:
            means[arm] = ([sum(v[j] for v in done) / len(done) for j in range(len(COLS))], len(done))
            lab = f"{arm} (n={len(done)})" if len(rs) > 1 else f"{arm} [{next(iter(rs))}]"
            print(f"{lab[:40]:40s} " + " ".join(fmt(x, j) for j, x in enumerate(means[arm][0])))
        else:
            print(f"{arm:40s} (not finished)")
    sd, df = pooled_sd()
    print(f"\n{'pooled seed SD (df=' + str(df) + ')':40s} " + " ".join(fmt(x, j) for j, x in enumerate(sd)))
    print("\ncontrasts (a - b; +- = 1 SE from the pooled seed SD; bpb: lower is better)")
    print(f"{'':58s} " + " ".join(f"{c:>6s}" for c in COLS))
    out_c = {}
    for lab, x, y in CONTRASTS:
        if x not in means or y not in means:
            print(f"{lab:58s} (pending)")
            continue
        (mx, nx), (my, ny) = means[x], means[y]
        d = [p - q for p, q in zip(mx, my)]
        se = [s * math.sqrt(1 / nx + 1 / ny) for s in sd]
        out_c[lab] = {"diff": d, "se": se}
        print(f"{lab[:58]:58s} " + " ".join(fmt(v, j) for j, v in enumerate(d)))
        print(f"{'   SE':58s} " + " ".join(fmt(v, j) for j, v in enumerate(se)))
    if a.json:
        json.dump({"cols": COLS, "runs": res, "means": means, "pooled_sd": sd, "pooled_df": df, "contrasts": out_c},
                  open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
