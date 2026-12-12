"""Single-format ablation with generator Qwen3.5-9B (multisample_dc_w1152, 3C = step 24588): tutorial-only and faq-only
Qwen3.5-9B streams (r4s_fmt_<f>_q9b_3x, 3 seeds) next to their Qwen3.5-2B counterparts (r4s_fmt_<f>_q2b_3x, 3 seeds),
mix8 2B (r4s_mix_q2b_3x, 3 seeds), mix8 9B (r4s_mix_3x, 2 seeds), mix16plan 9B (r4s_mix16plan_3x, 2 seeds) and
real_p12 (2 seeds). Rows/metrics from analysis/fmt_ablation_table.py (= realdecay_table.py:row() + MBPP / HumanEval
bpb). Contrasts: mean difference, SE = sqrt(sd_a^2 / n_a + sd_b^2 / n_b).

    python3 analysis/fmt_ablation_q9b_table.py [--json out.json]
"""
import argparse
import json
import math

from fmt_ablation_table import COLS, SEEDS, fmt, row, stats

ARMS = {
    "tutorial_q9b": [f"r4s_fmt_tutorial_q9b_3x{s}" for s in SEEDS],
    "faq_q9b": [f"r4s_fmt_faq_q9b_3x{s}" for s in SEEDS],
    "tutorial_q2b": [f"r4s_fmt_tutorial_q2b_3x{s}" for s in SEEDS],
    "faq_q2b": [f"r4s_fmt_faq_q2b_3x{s}" for s in SEEDS],
    "mix8_q2b": [f"r4s_mix_q2b_3x{s}" for s in SEEDS],
    "mix8_9b": ["r4s_mix_3x", "r4s_mix_3x_seed2"],
    "mix16plan_9b": ["r4s_mix16plan_3x", "r4s_mix16plan_3x_seed2"],
    "real_p12": ["real_p12", "real_p12_seed2"],
}
CONTRASTS = [("tutorial_q9b", "mix16plan_9b"), ("tutorial_q9b", "mix8_9b"), ("faq_q9b", "mix8_9b"),
             ("tutorial_q9b", "tutorial_q2b"), ("faq_q9b", "faq_q2b"), ("faq_q9b", "mix16plan_9b"),
             ("tutorial_q9b", "faq_q9b")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    res = {arm: {r: row(r) for r in rs} for arm, rs in ARMS.items()}
    print(f"{'arm / run':34s} " + " ".join(f"{c:>6s}" for c in COLS))
    summary = {}
    for arm, rs in res.items():
        done = [v for v in rs.values() if v is not None]
        for r, v in rs.items():
            print(f"  {r:32s} " + ("(not finished)" if v is None else " ".join(fmt(x, j) for j, x in enumerate(v))))
        if done:
            st = [stats([v[j] for v in done]) for j in range(len(COLS))]
            summary[arm] = st
            print(f"{arm + f' mean (n={len(done)})':34s} " + " ".join(fmt(s[0], j) for j, s in enumerate(st)))
            print(f"{arm + ' SD':34s} " + " ".join(fmt(s[1], j) for j, s in enumerate(st)))
        print()
    out = {"runs": res, "summary": {k: [{"mean": m, "sd": sd, "n": n} for m, sd, n in v] for k, v in summary.items()}}
    print("A minus B (mean diff ± SE; accuracies in points, bpb raw; negative bpb = A better)")
    print(f"{'':34s} " + " ".join(f"{c:>13s}" for c in COLS))
    diffs = {}
    for x, y in CONTRASTS:
        if x not in summary or y not in summary:
            continue
        d = []
        for j in range(len(COLS)):
            (ma, sa, na), (mb, sb, nb) = summary[x][j], summary[y][j]
            se = math.sqrt((sa ** 2 / na if na > 1 else 0) + (sb ** 2 / nb if nb > 1 else 0))
            d.append((ma - mb, se))
        diffs[f"{x} - {y}"] = d
        print(f"{x + ' - ' + y:34s} " + " ".join(
            (f"{v:+6.2f}±{e:5.2f}" if j < 9 else f"{v:+.4f}±{e:.4f}") for j, (v, e) in enumerate(d)))
    out["contrasts"] = {k: [{"diff": v, "se": e} for v, e in d] for k, d in diffs.items()}
    out["columns"] = COLS
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
