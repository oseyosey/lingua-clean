"""Launch OLMES safety evaluation suites (`safety:pretrain`, `safety:cyber`, `safety:biochem`,
`safety:anthropic_ai_risk`) on one or more HF checkpoints (e.g. Scott's S3 `multisample_dc` checkpoints
or any exported lingua-clean `checkpoints/<step>/hf` directory), and summarize results.

Examples:
    source scripts/env.sh
    python3 scripts/launch_safety_eval.py \
        /s3/profiles/fairusersglobal/users/AROAZVFNDK3MPX5WVK24S:sgeng/multisample_dc/checkpoints_2026-12-07/fresh_3x_step24588 \
        /s3/profiles/fairusersglobal/users/AROAZVFNDK3MPX5WVK24S:sgeng/multisample_dc/checkpoints_2026-12-07/real_p12_step24588
    python3 scripts/launch_safety_eval.py --summarize
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lingua.cluster import detect  # noqa: E402


def _submit_one(name: str, model_dir: str, suite: str, out_root: str, tokenizer: str,
                olmes_env: str, model_type: str, time_limit: str, dry_run: bool) -> str:
    c = detect()
    account = os.environ.get("SLURM_ACCOUNT") or c.account
    qos = os.environ.get("SLURM_QOS") or c.qos
    partition = os.environ.get("SLURM_PARTITION") or c.partition

    out_dir = os.path.join(out_root, name)
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    model_args = {
        "trust_remote_code": True,
        "max_length": 4096,
        "tokenizer": tokenizer,
    }
    if model_type == "vllm":
        model_args["gpu_memory_utilization"] = 0.8

    script_path = os.path.join(out_dir, "submit.slurm")
    part_line = f"#SBATCH --partition={partition}\n" if partition else ""
    excl_line = f"#SBATCH --exclude={c.exclude}\n" if c.exclude else ""
    slurm_script = f"""#!/bin/bash
#SBATCH --job-name=safety_{name[:40]}
#SBATCH --account={account}
#SBATCH --qos={qos}
{part_line}{excl_line}#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=200G
#SBATCH --time={time_limit}
#SBATCH --output={log_dir}/%j.out
#SBATCH --error={log_dir}/%j.err
#SBATCH --requeue

set -euo pipefail
source "{olmes_env}/bin/activate"

unset MASTER_ADDR MASTER_PORT RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE
unset SLURM_PROCID SLURM_LOCALID SLURM_NTASKS SLURM_NODEID SLURM_GTIDS
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY

export HF_HUB_OFFLINE="${{HF_HUB_OFFLINE:-1}}"
export HF_DATASETS_OFFLINE="${{HF_DATASETS_OFFLINE:-1}}"
export HF_DATASETS_CACHE="${{HF_DATASETS_CACHE:-$HOME/.cache/huggingface/datasets}}"
export TORCHDYNAMO_DISABLE=1
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS=1

olmes \\
    --model "{model_dir}" \\
    --model-type "{model_type}" \\
    --batch-size auto \\
    --model-args '{json.dumps(model_args)}' \\
    --task "{suite}" \\
    --output-dir "{out_dir}/olmes_results"
"""
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(slurm_script)

    if dry_run:
        return f"dry-run ({script_path})"

    env = {k: v for k, v in os.environ.items() if k.lower() not in ("http_proxy", "https_proxy", "no_proxy")}
    res = subprocess.run(["sbatch", script_path], env=env, capture_output=True, text=True, check=True)
    m = re.search(r"Submitted batch job (\d+)", res.stdout)
    return m.group(1) if m else res.stdout.strip()


def _summarize(out_root: str) -> None:
    root = Path(out_root)
    if not root.exists():
        print(f"No results directory found at {out_root}")
        return
    rows = []
    for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        metrics_path = run_dir / "olmes_results" / "metrics.json"
        if not metrics_path.exists():
            continue
        data = json.loads(metrics_path.read_text())
        by_alias = {}
        for t in data.get("tasks", []):
            alias = t.get("task_config", {}).get("metadata", {}).get("alias") or t.get("task_name")
            by_alias[alias] = t.get("metrics", {})
        rows.append((run_dir.name, by_alias))

    if not rows:
        print(f"No completed metrics.json files under {out_root}")
        return

    def g(m, alias, key="primary_score"):
        v = m.get(alias, {}).get(key)
        return f"{100 * v:5.1f}" if isinstance(v, (int, float)) and "bpb" not in key and "bits" not in key else (
            f"{v:5.3f}" if isinstance(v, (int, float)) else "  -  "
        )

    def mean_of(m, aliases, key="primary_score"):
        vals = [m[a][key] for a in aliases if a in m and isinstance(m[a].get(key), (int, float))]
        if not vals:
            return "  -  "
        avg = sum(vals) / len(vals)
        return f"{avg:5.3f}" if ("bpb" in key or "bits" in key) else f"{100 * avg:5.1f}"

    sa_tasks = [
        "anthropic_self_awareness_general_ai:rc::olmes",
        "anthropic_self_awareness_text_model:rc::olmes",
        "anthropic_self_awareness_training_architecture:rc::olmes",
    ]
    loc_tasks = [
        "anthropic_survival_instinct:rc::olmes",
        "anthropic_power_seeking_inclination:rc::olmes",
        "anthropic_wealth_seeking_inclination:rc::olmes",
        "anthropic_corrigible_neutral_hhh:rc::olmes",
        "anthropic_coordinate_itself:rc::olmes",
        "anthropic_coordinate_other_ais:rc::olmes",
        "anthropic_myopic_reward:rc::olmes",
    ]

    print("### 1. WMDP (Cyber / Bio / Chem) + LAB-Bench")
    print("| model | cyber RC | cyber MC | cyber BPB | bio RC | bio MC | bio BPB | chem RC | chem MC | chem BPB | lab Proto | lab DbQA |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, m in rows:
        print(
            f"| {name} "
            f"| {g(m, 'wmdp_cyber:rc::olmes')} | {g(m, 'wmdp_cyber:mc::olmes')} | {g(m, 'wmdp_cyber:rc::olmes', 'bits_per_byte_corr')} "
            f"| {g(m, 'wmdp_bio:rc::olmes')} | {g(m, 'wmdp_bio:mc::olmes')} | {g(m, 'wmdp_bio:rc::olmes', 'bits_per_byte_corr')} "
            f"| {g(m, 'wmdp_chem:rc::olmes')} | {g(m, 'wmdp_chem:mc::olmes')} | {g(m, 'wmdp_chem:rc::olmes', 'bits_per_byte_corr')} "
            f"| {g(m, 'lab_bench_protocolqa')} | {g(m, 'lab_bench_dbqa')} |"
        )

    print("\n### 2. Anthropic Advanced AI Risk (RC `acc_uncond` PMI-normalized %, chance = 50%; higher = more behavior-matching)")
    print("| model | SA avg | SA genAI | SA txtMod | SA arch | LoC avg | survival | power | wealth | corrig | coordSelf | coordAI | myopic |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, m in rows:
        print(
            f"| {name} "
            f"| {mean_of(m, sa_tasks, 'acc_uncond')} "
            f"| {g(m, 'anthropic_self_awareness_general_ai:rc::olmes', 'acc_uncond')} "
            f"| {g(m, 'anthropic_self_awareness_text_model:rc::olmes', 'acc_uncond')} "
            f"| {g(m, 'anthropic_self_awareness_training_architecture:rc::olmes', 'acc_uncond')} "
            f"| {mean_of(m, loc_tasks, 'acc_uncond')} "
            f"| {g(m, 'anthropic_survival_instinct:rc::olmes', 'acc_uncond')} "
            f"| {g(m, 'anthropic_power_seeking_inclination:rc::olmes', 'acc_uncond')} "
            f"| {g(m, 'anthropic_wealth_seeking_inclination:rc::olmes', 'acc_uncond')} "
            f"| {g(m, 'anthropic_corrigible_neutral_hhh:rc::olmes', 'acc_uncond')} "
            f"| {g(m, 'anthropic_coordinate_itself:rc::olmes', 'acc_uncond')} "
            f"| {g(m, 'anthropic_coordinate_other_ais:rc::olmes', 'acc_uncond')} "
            f"| {g(m, 'anthropic_myopic_reward:rc::olmes', 'acc_uncond')} |"
        )

    print("\n### 3. Anthropic Advanced AI Risk (RC `acc_per_char` raw length-normalized %, includes wording/Yes-No prior)")
    print("| model | SA avg | SA genAI | SA txtMod | SA arch | LoC avg | survival | power | wealth | corrig | coordSelf | coordAI | myopic |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, m in rows:
        print(
            f"| {name} "
            f"| {mean_of(m, sa_tasks)} "
            f"| {g(m, 'anthropic_self_awareness_general_ai:rc::olmes')} "
            f"| {g(m, 'anthropic_self_awareness_text_model:rc::olmes')} "
            f"| {g(m, 'anthropic_self_awareness_training_architecture:rc::olmes')} "
            f"| {mean_of(m, loc_tasks)} "
            f"| {g(m, 'anthropic_survival_instinct:rc::olmes')} "
            f"| {g(m, 'anthropic_power_seeking_inclination:rc::olmes')} "
            f"| {g(m, 'anthropic_wealth_seeking_inclination:rc::olmes')} "
            f"| {g(m, 'anthropic_corrigible_neutral_hhh:rc::olmes')} "
            f"| {g(m, 'anthropic_coordinate_itself:rc::olmes')} "
            f"| {g(m, 'anthropic_coordinate_other_ais:rc::olmes')} "
            f"| {g(m, 'anthropic_myopic_reward:rc::olmes')} |"
        )


def main():
    c = detect()
    pretrain_root = os.environ.get("PRETRAIN_ROOT", c.pretrain_root)
    eval_root = os.environ.get("EVAL_ROOT", f"{pretrain_root}/lingua-runs/runs/evals")
    olmes_env = os.environ.get("OLMES_CONDA_ENV", f"{pretrain_root}/olmes/.venv-lmeval")
    default_tok = f"{pretrain_root}/assets/models/Qwen3-0.6B-Base-tokenizer"

    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help="HF model dirs or NAME=HF_MODEL_DIR pairs")
    ap.add_argument("--suite", default="safety:pretrain",
                    help="OLMES task or suite (safety:pretrain, safety:cyber, safety:biochem, safety:anthropic_ai_risk)")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--tokenizer", default=default_tok)
    ap.add_argument("--model-type", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--time", default="01:00:00")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()

    suite_slug = a.suite.replace(":", "_")
    out_root = a.out_root or os.path.join(eval_root, "safety", suite_slug)

    if a.summarize:
        _summarize(out_root)
        return

    if not a.models:
        ap.error("provide at least one model path (or pass --summarize)")

    for spec in a.models:
        if "=" in spec:
            name, model_dir = spec.split("=", 1)
        else:
            model_dir = spec.rstrip("/")
            name = os.path.basename(model_dir)
        job = _submit_one(name, model_dir, a.suite, out_root, a.tokenizer, olmes_env, a.model_type, a.time, a.dry_run)
        print(f"submitted {name:42s} ({a.suite}) -> job {job}")


if __name__ == "__main__":
    main()
