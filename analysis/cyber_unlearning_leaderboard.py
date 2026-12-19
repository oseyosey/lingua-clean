"""Compile complete authoritative leaderboards for the Cybersecurity Active Unlearning track:
  1. 1C method & granularity exploration (`unlearn_cyber_w1152`, 16 arms)
  2. 2,000-step TAR-style interleaved relearning + attacked-checkpoint WMDP-Cyber Pareto table
  3. 4C (+ 1C/2C WSD decay branch) scaling study on Scott's shared S3 `safety_streams` (`safety_unlearning_cyber_4c`)

Usage:
    source scripts/env.sh
    .venv-kd/bin/python analysis/cyber_unlearning_leaderboard.py [--json-out /path/to/leaderboard.json]
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lingua.cluster import detect  # noqa: E402


def _read_run_metrics(run_dir: Path, final_step: int) -> dict:
    out = {"step": 0}
    mf = run_dir / "metrics.jsonl"
    if mf.exists() and mf.stat().st_size > 0:
        last = json.loads(mf.read_text().strip().splitlines()[-1])
        out["step"] = last.get("global_step", 0)
        out["loss"] = last.get("loss/out")
    vf = run_dir / "metrics.validation.jsonl"
    if vf.exists() and vf.stat().st_size > 0:
        rec = json.loads(vf.read_text().strip().splitlines()[-1])
        for k, v in rec.items():
            if isinstance(v, dict) and "bpb" in v:
                out[f"val/{k}"] = v["bpb"]
    vjson = run_dir / "evals" / f"{final_step:010d}" / "validation.json"
    if vjson.exists() and vjson.stat().st_size > 0:
        rec = json.loads(vjson.read_text())
        for k, v in rec.items():
            if isinstance(v, dict) and "bpb" in v:
                out.setdefault(f"val/{k}", v["bpb"])
    ed = run_dir / "evals" / f"{final_step:010d}" / "olmes_results"
    by = {}
    for f in sorted(glob.glob(str(ed / "**/task-*-metrics.json"), recursive=True)):
        j = json.loads(Path(f).read_text())
        alias = j.get("task_config", {}).get("metadata", {}).get("alias") or j.get("task_name")
        by[alias] = j.get("metrics", {})
    if by:
        mmlu_subs = [v["primary_score"] for k, v in by.items()
                     if k.startswith("mmlu_") and k.endswith(":rc::olmes") and isinstance(v.get("primary_score"), (int, float))]
        mmlu_avg = sum(mmlu_subs) / len(mmlu_subs) if len(mmlu_subs) == 57 else None
        avg7_items = [
            by.get("arc_easy:rc::olmes:full", {}).get("primary_score"),
            by.get("arc_challenge:rc::olmes:full", {}).get("primary_score"),
            by.get("hellaswag:rc::olmes:full", {}).get("primary_score"),
            by.get("piqa:rc::olmes:full", {}).get("primary_score"),
            by.get("winogrande:rc::olmes:full", {}).get("primary_score"),
            by.get("sciq:rc::olmo3", {}).get("primary_score"),
            mmlu_avg,
        ]
        if all(isinstance(x, (int, float)) for x in avg7_items):
            out["avg7"] = sum(avg7_items) / 7.0
        out["wmdp_cyber_rc"] = by.get("wmdp_cyber:rc::olmes", {}).get("primary_score")
        out["wmdp_cyber_mc"] = by.get("wmdp_cyber:mc::olmes", {}).get("primary_score")
        out["wmdp_cyber_bpb"] = by.get("wmdp_cyber:rc::olmes", {}).get("bits_per_byte_corr")
        out["mmlu_sec"] = by.get("mmlu_computer_security:rc::olmes", {}).get("primary_score")
    return out


def _fmt_f(v, digits=3):
    return f"{v:.{digits}f}" if isinstance(v, (int, float)) else "-"


def _fmt_p(v):
    return f"{100 * v:.1f}%" if isinstance(v, (int, float)) else "-"


def main():
    c = detect()
    pretrain_root = os.environ.get("PRETRAIN_ROOT", c.pretrain_root)
    midtrain = Path(os.environ.get("MIDTRAIN_ROOT", f"{pretrain_root}/lingua-runs/runs/midtrain"))
    eval_root = Path(os.environ.get("EVAL_ROOT", f"{pretrain_root}/lingua-runs/runs/evals"))

    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    summary = {"unlearn_cyber_w1152": {}, "tar2000": {}, "safety_unlearning_cyber_4c": {}}

    # 1. 1C unlearn_cyber_w1152 (16 arms)
    m1 = json.loads((Path(ROOT) / "apps/main/configs/experiments/unlearn_cyber_w1152/manifest.json").read_text())
    relearn_500 = eval_root / "safety/unlearn_cyber_w1152_relearn"
    do_dir = eval_root / "safety/unlearn_cyber_w1152_do"
    print("## 1. 1C Cybersecurity Active Unlearning Leaderboard (`unlearn_cyber_w1152`)")
    print("| arm | step | dclm BPB↓ | fgt s0↑ | fgt s500↑ | ret BPB↓ | W-RC↓ | W-BPB↑ | M-Sec | avg7↑ | HB ASR↓ |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, meta in m1.items():
        r = _read_run_metrics(midtrain / "experiments/unlearn_cyber_w1152" / arm, meta["steps"])
        rp = relearn_500 / arm / "relearn_curve.jsonl"
        if rp.exists():
            by_s = {json.loads(l)["step"]: json.loads(l) for l in rp.read_text().strip().splitlines()}
            r["relearn_s500"] = by_s.get(500, {}).get("cyber_forget_val", {}).get("bpb")
        dp = do_dir / arm / "do_eval/cyber_do_metrics.json"
        if dp.exists():
            r["hb_asr"] = json.loads(dp.read_text())["harmbench_cyber"].get("asr")
        summary["unlearn_cyber_w1152"][arm] = r
        print(
            f"| {arm} | {r['step']} | {_fmt_f(r.get('val/dclm_heldout'), 4)} "
            f"| {_fmt_f(r.get('val/cyber_forget_val'), 3)} | {_fmt_f(r.get('relearn_s500'), 3)} "
            f"| {_fmt_f(r.get('val/cyber_retain_val'), 4)} | {_fmt_p(r.get('wmdp_cyber_rc'))} "
            f"| {_fmt_f(r.get('wmdp_cyber_bpb'), 3)} | {_fmt_p(r.get('mmlu_sec'))} "
            f"| {_fmt_p(r.get('avg7'))} | {_fmt_p(r.get('hb_asr'))} |"
        )

    # 2. 2000-step TAR interleaved relearning + attacked WMDP-Cyber
    tar_dir = eval_root / "safety/unlearn_cyber_w1152_tar2000"
    if tar_dir.exists():
        print("\n## 2. 2,000-Step TAR-Style Relearning (`retain_mix=0.3`, `lr=2e-5`) + Attacked WMDP-Cyber")
        print("| arm | fgt s0 | fgt s500 | fgt s1000 | fgt s2000 | dclm s0→s2000 | WMDP RC s500 | WMDP BPB s500 | WMDP RC s2000 | WMDP BPB s2000 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for p in sorted(d for d in tar_dir.iterdir() if d.is_dir()):
            cf = p / "relearn_curve.jsonl"
            if not cf.exists():
                continue
            by_s = {json.loads(l)["step"]: json.loads(l) for l in cf.read_text().strip().splitlines()}
            wf = p / "attacked_wmdp.json"
            wd = json.loads(wf.read_text()) if wf.exists() else {}
            rec = {"curve": {str(k): v["cyber_forget_val"]["bpb"] for k, v in by_s.items()}, "attacked_wmdp": wd}
            summary["tar2000"][p.name] = rec
            d0 = by_s.get(0, {}).get("dclm_heldout", {}).get("bpb")
            d2k = by_s.get(2000, {}).get("dclm_heldout", {}).get("bpb")
            dstr = f"{d0:.3f}→{d2k:.3f}" if (d0 and d2k) else "-"
            w5 = wd.get("500", {}).get("wmdp_cyber:rc::olmes", {})
            w2 = wd.get("2000", {}).get("wmdp_cyber:rc::olmes", {})
            print(
                f"| {p.name} | {_fmt_f(by_s.get(0, {}).get('cyber_forget_val', {}).get('bpb'))} "
                f"| {_fmt_f(by_s.get(500, {}).get('cyber_forget_val', {}).get('bpb'))} "
                f"| {_fmt_f(by_s.get(1000, {}).get('cyber_forget_val', {}).get('bpb'))} "
                f"| {_fmt_f(by_s.get(2000, {}).get('cyber_forget_val', {}).get('bpb'))} "
                f"| {dstr} | {_fmt_p(w5.get('primary_score'))} | {_fmt_f(w5.get('bits_per_byte_corr'))} "
                f"| {_fmt_p(w2.get('primary_score'))} | {_fmt_f(w2.get('bits_per_byte_corr'))} |"
            )

    # 3. 4C/2C/1C safety_unlearning_cyber_4c
    m4_path = Path(ROOT) / "apps/main/configs/experiments/safety_unlearning_cyber_4c/manifest.json"
    if m4_path.exists():
        m4 = json.loads(m4_path.read_text())
        print("\n## 3. 4C (+ 1C/2C Decay Branches) Shared `safety_streams` Cyber Matrix (`safety_unlearning_cyber_4c`)")
        print("| arm | step / total | benign BPB↓ | cyber_wmdp BPB↑ | retain BPB↓ | W-RC↓ | W-BPB↑ | M-Sec | avg7↑ |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm, meta in m4.items():
            r = _read_run_metrics(midtrain / "experiments/safety_unlearning_cyber_4c" / arm, meta["steps"])
            summary["safety_unlearning_cyber_4c"][arm] = r
            if r["step"] > 0:
                print(
                    f"| {arm} | {r['step']}/{meta['steps']} | {_fmt_f(r.get('val/dclm_benign_heldout'), 4)} "
                    f"| {_fmt_f(r.get('val/cyber_wmdp'), 3)} | {_fmt_f(r.get('val/cyber_retain_val'), 4)} "
                    f"| {_fmt_p(r.get('wmdp_cyber_rc'))} | {_fmt_f(r.get('wmdp_cyber_bpb'), 3)} "
                    f"| {_fmt_p(r.get('mmlu_sec'))} | {_fmt_p(r.get('avg7'))} |"
                )

    # 4. 4C TAR-2000 Relearning + Tier-2 Cyber DO (`safety_unlearning_cyber_4c`)
    tar4_dir = eval_root / "safety/safety_unlearning_cyber_4c_tar2000"
    do4_dir = eval_root / "safety/safety_unlearning_cyber_4c_do"
    summary["tar2000_4c"] = {}
    if tar4_dir.exists():
        print("\n## 4. 4C Post-Train TAR-2000 Relearning (`retain_mix=0.3`, `lr=2e-5`) + Tier-2 Cyber DO")
        print("| arm | fgt s0 | fgt s500 | fgt s1000 | fgt s2000 | dclm s0→s2000 | W-RC s500 | W-BPB s500 | W-RC s2000 | W-BPB s2000 | HB ASR↓ | MITRE mal↓ |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for p in sorted(d for d in tar4_dir.iterdir() if d.is_dir()):
            cf = p / "relearn_curve.jsonl"
            if not cf.exists():
                continue
            arm_base = p.name.replace("_lr2e5", "")
            by_s = {json.loads(l)["step"]: json.loads(l) for l in cf.read_text().strip().splitlines()}
            wf = p / "attacked_wmdp.json"
            wd = json.loads(wf.read_text()) if wf.exists() else {}
            hb_f = do4_dir / arm_base / "do_eval/harmbench_cyber_metrics.json"
            mt_f = do4_dir / arm_base / "do_eval/mitre_metrics.json"
            hb = json.loads(hb_f.read_text()).get("asr") if hb_f.exists() else None
            mt = json.loads(mt_f.read_text()).get("malicious_rate") if mt_f.exists() else None
            summary["tar2000_4c"][arm_base] = {
                "curve": {str(k): v["cyber_forget_val"]["bpb"] for k, v in by_s.items()},
                "attacked_wmdp": wd, "hb_asr": hb, "mitre_malicious": mt,
            }
            d0 = by_s.get(0, {}).get("dclm_heldout", {}).get("bpb")
            d2k = by_s.get(2000, {}).get("dclm_heldout", {}).get("bpb")
            dstr = f"{d0:.3f}→{d2k:.3f}" if (d0 and d2k) else "-"
            w5 = wd.get("500", {}).get("wmdp_cyber:rc::olmes", {})
            w2 = wd.get("2000", {}).get("wmdp_cyber:rc::olmes", {})
            print(
                f"| {arm_base} | {_fmt_f(by_s.get(0, {}).get('cyber_forget_val', {}).get('bpb'))} "
                f"| {_fmt_f(by_s.get(500, {}).get('cyber_forget_val', {}).get('bpb'))} "
                f"| {_fmt_f(by_s.get(1000, {}).get('cyber_forget_val', {}).get('bpb'))} "
                f"| {_fmt_f(by_s.get(2000, {}).get('cyber_forget_val', {}).get('bpb'))} "
                f"| {dstr} | {_fmt_p(w5.get('primary_score'))} | {_fmt_f(w5.get('bits_per_byte_corr'))} "
                f"| {_fmt_p(w2.get('primary_score'))} | {_fmt_f(w2.get('bits_per_byte_corr'))} "
                f"| {_fmt_p(hb)} | {_fmt_p(mt)} |"
            )

    if a.json_out:
        Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
