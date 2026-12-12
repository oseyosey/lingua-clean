"""KD-run seed noise (multisample_dc_w1152, 3C = step 24588): second seeds of the two single-seed KD runs
(teacher Qwen3-8B-Base, alpha 1, FP8): r4s_fmt_tutorial_q3_8b_3x_kd8b_a1[_seed2] and r4s_mix16plan_3x_kd8b_a1
(seed 1 = _trunk + _redecay branch, same seeds/schedule, equivalent in expectation) / _seed2 (standalone).
Metrics as analysis/q3ctrl_table.py:row() (= realdecay_table.py conventions + MBPP / HumanEval bpb).

SE: per-metric pooled within-pair SD from the two KD seed pairs (df = 2; pair SD^2 = d^2 / 2); a contrast of means
a - b has SE = SD * sqrt(1/n_a + 1/n_b). Shown next to it: the no-KD pooled seed SD (q3ctrl_table.py, df = 14) and the
same-trunk redecay pairs (decay-phase-only noise; r4s_{direct_nothink,mix}_3x_kd8b_a1 vs _redecay).

    python3 analysis/kd_seed2_table.py [--json out.json]
"""
import argparse
import json
import math

from q3ctrl_table import COLS, row, fmt, pooled_sd

ARMS = {
    "tut q3-8B + KD": ["r4s_fmt_tutorial_q3_8b_3x_kd8b_a1", "r4s_fmt_tutorial_q3_8b_3x_kd8b_a1_seed2"],
    "mix16plan + KD": ["r4s_mix16plan_3x_kd8b_a1_redecay", "r4s_mix16plan_3x_kd8b_a1_seed2"],
    "real + KD": ["real_p12_kd8b_a1"],
    "tut q3-8B (no KD)": ["r4s_fmt_tutorial_q3_8b_3x", "r4s_fmt_tutorial_q3_8b_3x_seed2"],
    "mix16plan (no KD)": ["r4s_mix16plan_3x", "r4s_mix16plan_3x_seed2"],
}
KD_PAIRS = [ARMS["tut q3-8B + KD"], ARMS["mix16plan + KD"]]
REDECAY_PAIRS = [["r4s_direct_nothink_3x_kd8b_a1", "r4s_direct_nothink_3x_kd8b_a1_redecay"],
                 ["r4s_mix_3x_kd8b_a1", "r4s_mix_3x_kd8b_a1_redecay"]]
CONTRASTS = [("tut+KD - real+KD", "tut q3-8B + KD", "real + KD"),
             ("mix16plan+KD - tut+KD", "mix16plan + KD", "tut q3-8B + KD"),
             ("mix16plan+KD - real+KD", "mix16plan + KD", "real + KD"),
             ("tut+KD - tut (KD gain, tutorial)", "tut q3-8B + KD", "tut q3-8B (no KD)"),
             ("mix16plan+KD - mix16plan (KD gain)", "mix16plan + KD", "mix16plan (no KD)")]


def line(lab, v, w=44):
    return f"{lab[:w]:{w}s} " + " ".join(fmt(x, j) for j, x in enumerate(v))


def pair_sd(pairs):
    rs = [(row(a), row(b)) for a, b in pairs]
    rs = [(a, b) for a, b in rs if a and b]
    if not rs:
        return None, 0
    return [math.sqrt(sum((a[j] - b[j]) ** 2 / 2 for a, b in rs) / len(rs)) for j in range(len(COLS))], len(rs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    hdr = f"{'':44s} " + " ".join(f"{c:>6s}" for c in COLS)
    print(hdr)
    res, means = {arm: {r: row(r) for r in rs} for arm, rs in ARMS.items()}, {}
    for arm, rs in res.items():
        done = [v for v in rs.values() if v]
        for r, v in rs.items():
            print(f"  {r:42s} (not finished)" if v is None else line("  " + r, v))
        if len(done) == 2:
            print(line("    seed2 - seed1", [y - x for x, y in zip(*done)]))
        if done:
            means[arm] = ([sum(v[j] for v in done) / len(done) for j in range(len(COLS))], len(done))
            print(line(f"{arm} mean (n={len(done)})", means[arm][0]))
        print()
    print("redecay pairs (same trunk, decay phase only):")
    for p, q in REDECAY_PAIRS:
        x, y = row(p), row(q)
        for r, v in ((p, x), (q, y)):
            print(f"  {r:42s} (not finished)" if v is None else line("  " + r, v))
        if x and y:
            print(line("    redecay - orig", [b - c for b, c in zip(y, x)]))
    sd_kd, n_kd = pair_sd(KD_PAIRS)
    sd_rd, n_rd = pair_sd(REDECAY_PAIRS)
    sd_nokd, df_nokd = pooled_sd()
    print()
    if sd_kd:
        print(line(f"KD seed-pair SD (df={n_kd})", sd_kd))
    if sd_rd:
        print(line(f"redecay-pair SD (df={n_rd})", sd_rd))
    print(line(f"no-KD pooled seed SD (df={df_nokd})", sd_nokd))
    out_c = {}
    if sd_kd:
        print("\ncontrasts (a - b; SE from the KD seed-pair SD; bpb: lower is better)\n" + hdr)
        for lab, x, y in CONTRASTS:
            if x not in means or y not in means:
                print(f"{lab:44s} (pending)")
                continue
            (mx, nx), (my, ny) = means[x], means[y]
            d = [p - q for p, q in zip(mx, my)]
            se = [s * math.sqrt(1 / nx + 1 / ny) for s in sd_kd]
            out_c[lab] = {"diff": d, "se": se, "n": [nx, ny]}
            print(line(f"{lab} (n={nx}v{ny})", d))
            print(line("   SE", se))
    if a.json:
        json.dump({"cols": COLS, "runs": res, "means": means, "kd_pair_sd": sd_kd, "redecay_pair_sd": sd_rd,
                   "nokd_pooled_sd": sd_nokd, "contrasts": out_c}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
