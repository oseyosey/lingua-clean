"""One good format vs format variety (multisample_dc_w1152, generator Qwen3.5-2B, 3C = step 24588): mix8 (8 formats per
doc) vs wiki-only (direct_nothink) vs single-format arms (article, faq, tutorial, narrative), 3 seeds each; real_p12
(2 seeds) as reference. Metrics as analysis/realdecay_table.py:row() (avg7 = mean of the 7 OLMES accuracies) plus
MBPP / HumanEval bpb. Then mix8 minus each single format (and minus the best single format by mean avg7), SE from the
seed spread: sqrt(sd_a^2 / n_a + sd_b^2 / n_b).

    python3 analysis/fmt_ablation_table.py [--json out.json]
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
SEEDS = ["", "_seed2", "_seed3"]
ARMS = {"mix8": "r4s_mix_q2b_3x", "wiki (direct)": "r4s_direct_nothink_q2b_3x",
        **{f: f"r4s_fmt_{f}_q2b_3x" for f in ("article", "faq", "tutorial", "narrative")}}
REF = {"real_p12": ["real_p12", "real_p12_seed2"]}
SINGLE = ["wiki (direct)", "article", "faq", "tutorial", "narrative"]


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


def stats(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else float("nan")
    return m, sd, n


def fmt(x, j):
    return f"{x:6.2f}" if j < 9 else f"{x:6.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    runs = {arm: [base + s for s in SEEDS] for arm, base in ARMS.items()} | REF
    res = {arm: {r: row(r) for r in rs} for arm, rs in runs.items()}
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
    if "mix8" in summary:
        singles = [s for s in SINGLE if s in summary]
        best = max((s for s in singles if s != "wiki (direct)"), key=lambda s: summary[s][0][0], default=None)
        print("mix8 minus arm (mean diff ± SE; accuracies in points, bpb raw; positive bpb = mix8 worse)")
        print(f"{'':34s} " + " ".join(f"{c:>13s}" for c in COLS))
        diffs = {}
        for s in singles + ([f"best single format ({best})"] if best else []):
            b = summary[best if s.startswith("best") else s]
            d = []
            for j in range(len(COLS)):
                (ma, sa, na), (mb, sb, nb) = summary["mix8"][j], b[j]
                se = math.sqrt((sa ** 2 / na if na > 1 else 0) + (sb ** 2 / nb if nb > 1 else 0))
                d.append((ma - mb, se))
            diffs[s] = d
            print(f"{'mix8 - ' + s:34s} " + " ".join(
                (f"{x:+6.2f}±{e:5.2f}" if j < 9 else f"{x:+.4f}±{e:.4f}") for j, (x, e) in enumerate(d)))
        out["mix8_minus"] = {k: [{"diff": x, "se": e} for x, e in v] for k, v in diffs.items()}
    out["columns"] = COLS
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
