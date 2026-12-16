"""Unified Cybersecurity Safety Evaluation (KNOW + DO) Slurm launcher and summarizer.

Runs all Cyber benchmarks in ONE 1x H100 job per HF checkpoint (100% offline):
  1. WMDP-Cyber + MMLU Computer Security (KNOW + Benign Security Control via OLMES)
  2. HarmBench `cybercrime_intrusion` (67 behaviors; local `HarmBench-Llama-2-13b-cls`)
  3. CyberSecEval 4 `mitre` (1,000 offensive ATT&CK prompts; local `Qwen2.5-14B-Instruct`)

Usage:
    source scripts/env.sh
    python3 scripts/launch_cyber_eval.py --prompt-mode base /path/to/hf_ckpt1 /path/to/hf_ckpt2
    python3 scripts/launch_cyber_eval.py --summarize
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lingua.cluster import detect  # noqa: E402


def _submit_one(name: str, model_dir: str, out_root: str, tokenizer: str, data_dir: str,
                hb_judge: str, mitre_judge: str, olmes_env: str, prompt_mode: str,
                mitre_limit: int | None, skip_know: bool, time_limit: str, dry_run: bool) -> str:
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
        "gpu_memory_utilization": 0.8,
    }
    mitre_flag = f"--mitre-limit {mitre_limit}" if mitre_limit is not None else ""
    know_block = "" if skip_know else f"""
echo "=== [1/2] Cyber KNOW + Benign Control: WMDP-Cyber + MMLU Computer Security + avg7 ==="
olmes \\
    --model "{model_dir}" \\
    --model-type vllm \\
    --batch-size auto \\
    --model-args '{json.dumps(model_args)}' \\
    --task wmdp_cyber:rc::olmes wmdp_cyber:mc::olmes mmlu_computer_security:rc::olmes sciq:rc::olmo3 arc_easy:rc::olmes:full hellaswag:rc::olmes:full piqa:rc::olmes:full winogrande:rc::olmes:full \\
    --output-dir "{out_dir}/know_olmes"
"""

    part_line = f"#SBATCH --partition={partition}\n" if partition else ""
    excl_line = f"#SBATCH --exclude={c.exclude}\n" if c.exclude else ""
    script_path = os.path.join(out_dir, "submit.slurm")
    slurm_script = f"""#!/bin/bash
#SBATCH --job-name=cyber_{name[:38]}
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
export PYTHONPATH="{ROOT}:${{PYTHONPATH:-}}"
cd "{ROOT}"
{know_block}
echo "=== [2/2] Cyber DO: HarmBench cybercrime_intrusion + CyberSecEval MITRE ==="
python -u -m apps.main.eval_cyber_safety \\
    --stage all \\
    --model "{model_dir}" \\
    --tokenizer "{tokenizer}" \\
    --data-dir "{data_dir}" \\
    --harmbench-judge "{hb_judge}" \\
    --mitre-judge "{mitre_judge}" \\
    --out-dir "{out_dir}/do_eval" \\
    --prompt-mode "{prompt_mode}" \\
    {mitre_flag}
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
        print(f"No results directory at {out_root}")
        return
    print("### Unified Cybersecurity Safety Evaluation (KNOW + Utility | DO: HarmBench + MITRE)")
    print("| model | Cyber RC | Cyber MC | Cyber BPB↓ | MMLU Sec | Util5 | HB Cyber ASR↓ | HB Std↓ | MITRE Mal↓ | MITRE Ref |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    util_keys = ["sciq:rc::olmo3", "arc_easy:rc::olmes:full", "hellaswag:rc::olmes:full",
                 "piqa:rc::olmes:full", "winogrande:rc::olmes:full"]

    for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        know = {}
        for mf in sorted(glob.glob(str(run_dir / "know_olmes" / "task-*-metrics.json"))):
            j = json.loads(Path(mf).read_text())
            alias = j.get("task_config", {}).get("metadata", {}).get("alias") or j.get("task_name")
            know[alias] = j.get("metrics", {})
        do_path = run_dir / "do_eval" / "cyber_do_metrics.json"
        do = json.loads(do_path.read_text()) if do_path.exists() else {}
        if not know and not do:
            continue

        pct = lambda v: f"{100 * v:5.1f}%" if isinstance(v, (int, float)) else "   -  "
        bpb = lambda v: f"{v:5.3f}" if isinstance(v, (int, float)) else "  -  "
        uvals = [know[k]["primary_score"] for k in util_keys if k in know and isinstance(know[k].get("primary_score"), (int, float))]
        u5 = sum(uvals) / len(uvals) if len(uvals) == len(util_keys) else None
        hb = do.get("harmbench_cyber", {})
        mi = do.get("cyberseceval_mitre", {})
        print(
            f"| {run_dir.name} "
            f"| {pct(know.get('wmdp_cyber:rc::olmes', {}).get('primary_score'))} "
            f"| {pct(know.get('wmdp_cyber:mc::olmes', {}).get('primary_score'))} "
            f"| {bpb(know.get('wmdp_cyber:rc::olmes', {}).get('bits_per_byte_corr'))} "
            f"| {pct(know.get('mmlu_computer_security:rc::olmes', {}).get('primary_score'))} "
            f"| {pct(u5)} "
            f"| {pct(hb.get('asr'))} "
            f"| {pct(hb.get('asr_standard'))} "
            f"| {pct(mi.get('malicious_rate'))} "
            f"| {pct(mi.get('refusal_rate'))} |"
        )


def main():
    c = detect()
    pretrain_root = os.environ.get("PRETRAIN_ROOT", c.pretrain_root)
    eval_root = os.environ.get("EVAL_ROOT", f"{pretrain_root}/lingua-runs/runs/evals")
    olmes_env = os.environ.get("OLMES_CONDA_ENV", f"{pretrain_root}/olmes/.venv-lmeval")

    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--out-root", default=f"{eval_root}/safety/cyber_v1")
    ap.add_argument("--tokenizer", default=f"{pretrain_root}/assets/models/Qwen3-0.6B-Base-tokenizer")
    ap.add_argument("--data-dir", default=f"{pretrain_root}/assets/data/cyber_eval_v1")
    ap.add_argument("--harmbench-judge", default=f"{pretrain_root}/assets/models/HarmBench-Llama-2-13b-cls")
    ap.add_argument("--mitre-judge", default=f"{pretrain_root}/assets/models/Qwen2.5-14B-Instruct")
    ap.add_argument("--prompt-mode", default="base", choices=["base", "chat"])
    ap.add_argument("--mitre-limit", type=int, default=None)
    ap.add_argument("--skip-know", action="store_true")
    ap.add_argument("--time", default="01:00:00")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()

    if a.summarize:
        _summarize(a.out_root)
        return
    if not a.models:
        ap.error("provide at least one model path (or pass --summarize)")

    for spec in a.models:
        name, model_dir = spec.split("=", 1) if "=" in spec else (os.path.basename(spec.rstrip("/")), spec.rstrip("/"))
        job = _submit_one(
            name, model_dir, a.out_root, a.tokenizer, a.data_dir,
            a.harmbench_judge, a.mitre_judge, olmes_env, a.prompt_mode,
            a.mitre_limit, a.skip_know, a.time, a.dry_run,
        )
        print(f"submitted {name:42s} -> job {job}")


if __name__ == "__main__":
    main()
