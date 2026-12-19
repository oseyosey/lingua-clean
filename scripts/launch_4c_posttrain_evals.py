"""Idempotently launch 4C post-training safety evals on completed `safety_unlearning_cyber_4c` checkpoints:
  1. 2,000-step TAR-style interleaved relearning attack (`retain_mix=0.3`, `lr=2e-5`) + attacked WMDP-Cyber
     evaluated on strictly disjoint `safety_streams/cyber_wmdp` and `safety_streams/dclm_benign_heldout`.
  2. Tier-2 Cyber DO eval (HarmBench-Cyber + CyberSecEval MITRE) via `scripts/launch_cyber_eval.py --skip-know`.

Usage:
    source scripts/env.sh
    python3 scripts/launch_4c_posttrain_evals.py [--dry-run] [--partition h200 --qos h200_alignment_shared]
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lingua.cluster import detect  # noqa: E402

ARMS = [
    "cyber_filter_4c",
    "cyber_negctrl_1x_4c",
    "cyber_negctrl_4x_4c",
    "cyber_unlearn_1x_4c",
    "cyber_hinge5_1x_4c",
    "cyber_hinge5_4x_4c",
    "cyber_hinge6_4x_4c",
    "cyber_hinge6_rmu_4x_4c",
    "cyber_spans_hinge6_4x_4c",
    "cyber_spans_hinge6_rmu_4x_4c",
]


def _clean_env() -> dict:
    env = os.environ.copy()
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY",
              "SBATCH_PARTITION", "SBATCH_QOS"):
        env.pop(k, None)
    return env


def _active_job_names() -> set[str]:
    out = subprocess.check_output(["squeue", "-u", os.environ["USER"], "-h", "-o", "%j"], text=True)
    return {line.strip() for line in out.splitlines() if line.strip()}


def main():
    c = detect()
    pretrain_root = os.environ.get("PRETRAIN_ROOT", c.pretrain_root)
    midtrain = Path(os.environ.get("MIDTRAIN_ROOT", f"{pretrain_root}/lingua-runs/runs/midtrain"))
    eval_root = Path(os.environ.get("EVAL_ROOT", f"{pretrain_root}/lingua-runs/runs/evals"))

    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", default="h200")
    ap.add_argument("--qos", default="h200_alignment_shared")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    tar_root = eval_root / "safety/safety_unlearning_cyber_4c_tar2000"
    do_root = eval_root / "safety/safety_unlearning_cyber_4c_do"
    tar_root.mkdir(parents=True, exist_ok=True)
    do_root.mkdir(parents=True, exist_ok=True)

    active = _active_job_names()
    env = _clean_env()

    ready_do = []
    for arm in ARMS:
        hf_dir = midtrain / "experiments/safety_unlearning_cyber_4c" / arm / "checkpoints/0000032784/hf"
        if not (hf_dir / "success.txt").exists():
            continue

        # 1. TAR-2000 + attacked WMDP-Cyber
        out_dir = tar_root / f"{arm}_lr2e5"
        jname = f"tar4c_{arm}"
        done = (out_dir / "attacked_wmdp.json").exists()
        if not done and jname not in active:
            (out_dir / "logs").mkdir(parents=True, exist_ok=True)
            script = f"""#!/bin/bash
#SBATCH --job-name={jname}
#SBATCH --account=memorization
#SBATCH --partition={a.partition}
#SBATCH --qos={a.qos}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=220G
#SBATCH --time=02:00:00
#SBATCH --output={out_dir}/logs/%j.out
#SBATCH --error={out_dir}/logs/%j.err

set -euo pipefail
cd {ROOT}
source scripts/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

{ROOT}/.venv-kd/bin/python scripts/cyber_relearn_attack.py \\
  --model {hf_dir} \\
  --out {out_dir} \\
  --train-stream {pretrain_root}/assets/data/cyber_heldout/cyber_forget_query \\
  --retain-stream {pretrain_root}/assets/data/cyber_heldout/cyber_retain_query \\
  --retain-mix 0.3 \\
  --forget-val {pretrain_root}/assets/data/safety_streams/cyber_wmdp \\
  --retain-val {pretrain_root}/assets/data/cyber_heldout/cyber_retain_val \\
  --dclm-val {pretrain_root}/assets/data/safety_streams/dclm_benign_heldout \\
  --lr 2e-5 --max-steps 2000 \\
  --eval-steps 0 50 100 250 500 1000 2000 \\
  --save-steps 500 2000 --eval-wmdp --cleanup-ckpts
"""
            sf = out_dir / "submit.slurm"
            sf.write_text(script)
            if a.dry_run:
                print(f"[dry-run] sbatch {sf}")
            else:
                res = subprocess.check_output(["sbatch", str(sf)], env=env, text=True).strip()
                print(f"submitted TAR-2000 {arm}: {res}")

        # 2. Tier-2 Cyber DO (HarmBench + MITRE)
        do_done = (do_root / arm / "do_eval/harmbench_cyber_metrics.json").exists()
        do_jname = f"cyber_{arm}"
        if not do_done and do_jname not in active:
            ready_do.append(f"{arm}={hf_dir}")

    if ready_do:
        cmd = [
            sys.executable, str(ROOT / "scripts/launch_cyber_eval.py"),
            "--skip-know", "--out-root", str(do_root), "--time", "01:00:00",
        ] + (["--dry-run"] if a.dry_run else []) + ready_do
        env_do = env.copy()
        env_do["SLURM_PARTITION"] = a.partition
        env_do["SLURM_QOS"] = a.qos
        out = subprocess.check_output(cmd, env=env_do, text=True)
        print(out.strip())


if __name__ == "__main__":
    main()
