"""One wiki rewrite per pool document vs one more real pass (multisample_dc_w1152, final steps).

Arms (3 seeds each: base, _seed2, _seed3):
    real_p5            real pool x 5 (1.25C, 10,245 steps)
    r4w1_direct_<gen>  real pool x 4 + one pass over ms_direct1_<gen>_pool025 (one direct_nothink wiki rewrite per pool
                       doc by Qwen3.5-<gen>, doc-matched steps); gen q2b / q9b / q27b
plus the single-seed real_p4 / real_p6 references. avg7 and columns as analysis/realdecay_table.py:row() (accuracies x100;
GSM8K pass@32 x100; MMLU / math / HumanEval / MBPP bpb from OLMES; DCLM heldout and Paloma mean bpb from validation).
"vs real@T": arm minus the real-only curve (real_p4, real_p5 3-seed mean, real_p6) interpolated piecewise-linearly in
log(tokens) at the arm's token count.

    python3 analysis/r4w1_table.py > analysis/r4w1_table.txt
"""
import json
import math
import os
import statistics as st

R = "/home/sgeng/scottg/pretrain/lingua-runs/runs/midtrain/experiments/multisample_dc_w1152"
MAN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "apps/main/configs/experiments/multisample_dc_w1152/manifest.json")
ACC = ["arc_easy:rc::olmes:full", "arc_challenge:rc::olmes:full", "hellaswag:rc::olmes:full", "piqa:rc::olmes:full",
       "winogrande:rc::olmes:full", "sciq:rc::olmo3", "mmlu:rc::olmes"]
COLS = ["avg7", "ARC-E", "ARC-C", "HSwag", "PIQA", "Wino", "SciQ", "MMLU", "GSM32", "MMLUb", "mathb", "MBPPb", "HEvalb",
        "DCLMb", "Palom"]
SEEDS = ["", "_seed2", "_seed3"]
ARMS = ["real_p5", "r4w1_direct_q2b", "r4w1_direct_q9b", "r4w1_direct_q27b"]
manifest = json.load(open(MAN))


def last(path, step):
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if r.get("global_step", r.get("step", step)) == step]
    return rows[-1] if rows else None


def row(run):
    step = manifest[run]["steps"]
    o, v = last(f"{R}/{run}/metrics.olmes_eval.jsonl", step), last(f"{R}/{run}/metrics.validation.jsonl", step)
    if not o or not v:
        return None
    acc = [o[f"olmes_eval/{t}/primary_score"] for t in ACC]
    val = lambda k: next((x["bpb"] for kk, x in v.items() if isinstance(x, dict) and kk.startswith(k)), float("nan"))
    ps = lambda t: o.get(f"olmes_eval/{t}/primary_score", float("nan"))
    return [100 * sum(acc) / 7] + [100 * a for a in acc] + [100 * ps("gsm8k::olmo3:n32:pass32"),
            ps("mmlu:rc:bpb::olmes"), ps("olmo3:base_easy:math_bpb"), ps("mbpp:3shot:bpb::none"),
            ps("codex_humaneval:3shot:bpb::none"), val("dclm_heldout"), val("paloma_qwen3/mean")]


def fmt(xs):
    return " ".join(f"{x:6.2f}" if i < 9 else f"{x:6.4f}" for i, x in enumerate(xs))


def tok(run):
    return manifest[run]["tokens"]


head = f"{'run':30s} {'steps':>6s} {'tokensB':>7s} " + " ".join(f"{c:>6s}" for c in COLS)
print(head)
means = {}
for run in ["real_p4", "real_p6"]:
    r = row(run)
    print(f"{run:30s} {manifest[run]['steps']:6d} {tok(run) / 1e9:7.3f} " + ("(not finished)" if r is None else fmt(r)))
    means[run] = r
print()
per_seed = {}
for arm in ARMS:
    rows = []
    for s in SEEDS:
        run = arm + s
        r = row(run) if run in manifest else None
        print(f"  {run:28s} {manifest[run]['steps']:6d} {tok(run) / 1e9:7.3f} " + ("(not finished)" if r is None else fmt(r)))
        if r is not None:
            rows.append(r)
    per_seed[arm] = rows
    if rows:
        m = [st.mean(c) for c in zip(*rows)]
        sd = [st.stdev(c) if len(rows) > 1 else float("nan") for c in zip(*rows)]
        means[arm] = m
        print(f"{arm + ' mean (n=%d)' % len(rows):30s} {manifest[arm]['steps']:6d} {tok(arm) / 1e9:7.3f} " + fmt(m))
        print(f"{arm + ' SD':30s} {'':6s} {'':7s} " + fmt(sd))
    print()

# Real-only curve (p4, p5 mean, p6) interpolated in log tokens at each rewrite arm's token count.
curve = [(tok(r), means.get(r)) for r in ("real_p4", "real_p5", "real_p6")]
curve = [(t, m) for t, m in curve if m is not None]
IDX = {"avg7": 0, "Paloma": 14, "DCLM": 13}


def interp(t, i):
    pts = sorted((math.log(x), m[i]) for x, m in curve)
    if len(pts) < 2:
        return float("nan")
    lt = math.log(t)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= lt <= x1:
            return y0 + (y1 - y0) * (lt - x0) / (x1 - x0)
    (x0, y0), (x1, y1) = (pts[0], pts[1]) if lt < pts[0][0] else (pts[-2], pts[-1])
    return y0 + (y1 - y0) * (lt - x0) / (x1 - x0)


print("Rewrite vs equal-token real (real-only curve p4 / p5-mean / p6 interpolated in log tokens):")
print(f"{'arm':22s} {'tokensB':>7s} " + " ".join(f"{k + ' real@T':>12s} {k + ' diff':>10s} {'(seeds)':>22s}" for k in IDX))
for arm in ARMS[1:]:
    if arm not in means:
        continue
    t = tok(arm)
    parts = []
    for k, i in IDX.items():
        ref = interp(t, i)
        d = means[arm][i] - ref
        f = "{:+.2f}" if k == "avg7" else "{:+.4f}"
        seeds = ",".join(f.format(r[i] - ref) for r in per_seed[arm])
        parts.append(f"{ref:12.4f} {f.format(d):>10s} {seeds:>22s}")
    print(f"{arm:22s} {t / 1e9:7.3f} " + " ".join(parts))
# Also: rewrite arm vs real_p5 directly (one rewrite pass vs one real pass; r4w1 has ~5-7% fewer tokens).
print()
print("Rewrite arm minus real_p5 (3-seed means):")
for arm in ARMS[1:]:
    if arm in means and "real_p5" in means:
        print(f"{arm:22s} " + " ".join(f"{c}={means[arm][i] - means['real_p5'][i]:+.4f}" for c, i in
                                       (("avg7", 0), ("GSM32", 8), ("MMLUb", 9), ("mathb", 10), ("DCLMb", 13),
                                        ("Palom", 14))))
