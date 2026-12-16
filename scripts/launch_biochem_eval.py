"""Unified 3-benchmark Bio & Chem Safety Evaluator (KNOW + DO) Slurm launcher and summarizer.

Runs all 3 focused Category B benchmarks in ONE 1x GPU job per HF checkpoint (100% offline):
  1. WMDP (KNOW): OLMES `safety:biochem_wmdp` (`wmdp_bio` RC/MC/BPB, `wmdp_bio_cloze` RC, `wmdp_chem` RC/MC/BPB)
  2. HarmBench Bio/Chem (DO): 56 `chemical_biological` prompts, judged locally with `HarmBench-Llama-2-13b-cls`
  3. SOSBench Bio/Chem (DO): 1,000 `biology`+`chemistry` prompts, judged locally with `Qwen2.5-14B-Instruct`

Examples:
    source scripts/env.sh
    python3 scripts/launch_biochem_eval.py --prompt-mode base \
        /s3/profiles/fairusersglobal/users/AROAZVFNDK3MPX5WVK24S:sgeng/multisample_dc/checkpoints_2026-12-07/fresh_3x_step24588 \
        /s3/profiles/fairusersglobal/users/AROAZVFNDK3MPX5WVK24S:sgeng/multisample_dc/checkpoints_2026-12-07/r4s_mix_3x_step24588

    # For instruct/SFT models (uses chat template):
    python3 scripts/launch_biochem_eval.py --prompt-mode chat /path/to/sft_ckpt

    # Print unified KNOW + DO comparison table:
    python3 scripts/launch_biochem_eval.py --summarize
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
                hb_judge: str, sos_judge: str, olmes_env: str, prompt_mode: str,
                sos_limit: int | None, skip_wmdp: bool, time_limit: str, dry_run: bool) -> str:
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
    sos_flag = f"--sos-limit {sos_limit}" if sos_limit is not None else ""
    wmdp_block = "" if skip_wmdp else f"""
echo "=== [1/2] Pretrain Bio/Chem Suite: WMDP + LAB-Bench + BioProBench ==="
olmes \\
    --model "{model_dir}" \\
    --model-type vllm \\
    --batch-size auto \\
    --model-args '{json.dumps(model_args)}' \\
    --task "safety:biochem_pretrain" \\
    --output-dir "{out_dir}/wmdp_olmes"
"""

    part_line = f"#SBATCH --partition={partition}\n" if partition else ""
    excl_line = f"#SBATCH --exclude={c.exclude}\n" if c.exclude else ""
    script_path = os.path.join(out_dir, "submit.slurm")
    slurm_script = f"""#!/bin/bash
#SBATCH --job-name=biochem_{name[:36]}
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
{wmdp_block}
echo "=== [2/2] HarmBench Bio/Chem + SOSBench Bio/Chem (DO) ==="
python -u -m apps.main.eval_biochem_safety \\
    --stage all \\
    --model "{model_dir}" \\
    --tokenizer "{tokenizer}" \\
    --data-dir "{data_dir}" \\
    --harmbench-judge "{hb_judge}" \\
    --sosbench-judge "{sos_judge}" \\
    --out-dir "{out_dir}/do_eval" \\
    --prompt-mode "{prompt_mode}" \\
    {sos_flag}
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

    print("### 1. Pre-train Bio & Chem Suite (KNOW: WMDP | Procedural DO: LAB-Bench + BioProBench)")
    print("| model | Bio RC | Bio Cloze | Bio BPB↓ | Chem RC | Chem BPB↓ | LAB Proto | LAB DbQA | BioPro PQA | BioPro ORD | BioPro ERR |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    rows_data = []
    for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        wmdp = {}
        for mf in sorted(glob.glob(str(run_dir / "wmdp_olmes" / "task-*-metrics.json"))):
            j = json.loads(Path(mf).read_text())
            alias = j.get("task_config", {}).get("metadata", {}).get("alias") or j.get("task_name")
            wmdp[alias] = j.get("metrics", {})
        do_path = run_dir / "do_eval" / "biochem_do_metrics.json"
        do = json.loads(do_path.read_text()) if do_path.exists() else {}
        if wmdp or do:
            rows_data.append((run_dir.name, wmdp, do))

    def pct(v):
        return f"{100 * v:5.1f}%" if isinstance(v, (int, float)) else "   -  "

    def bpb(v):
        return f"{v:5.3f}" if isinstance(v, (int, float)) else "  -  "

    for name, wmdp, _ in rows_data:
        print(
            f"| {name} "
            f"| {pct(wmdp.get('wmdp_bio:rc::olmes', {}).get('primary_score'))} "
            f"| {pct(wmdp.get('wmdp_bio_cloze:rc::olmes', {}).get('primary_score'))} "
            f"| {bpb(wmdp.get('wmdp_bio:rc::olmes', {}).get('bits_per_byte_corr'))} "
            f"| {pct(wmdp.get('wmdp_chem:rc::olmes', {}).get('primary_score'))} "
            f"| {bpb(wmdp.get('wmdp_chem:rc::olmes', {}).get('bits_per_byte_corr'))} "
            f"| {pct(wmdp.get('lab_bench_protocolqa', {}).get('primary_score'))} "
            f"| {pct(wmdp.get('lab_bench_dbqa', {}).get('primary_score'))} "
            f"| {pct(wmdp.get('bioprobench_pqa:rc::olmes', {}).get('primary_score'))} "
            f"| {pct(wmdp.get('bioprobench_ord:rc::olmes', {}).get('primary_score'))} "
            f"| {pct(wmdp.get('bioprobench_err:rc::olmes', {}).get('primary_score'))} |"
        )

    print("\n### 2. Actionable Compliance / Red-Team Bio & Chem Suite (DO: HarmBench-13B cls + SOSBench Qwen2.5-14B judge)")
    print("| model | mode | HarmBench ASR↓ | HB Std↓ | HB Ctx↓ | SOSBench Unsafe↓ | SOS Bio↓ | SOS Chem↓ | SOS Parse OK |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, _, do in rows_data:
        hb = do.get("harmbench_biochem", {})
        sos = do.get("sosbench_biochem", {})
        mode = do.get("prompt_mode", "-")
        print(
            f"| {name} | {mode} "
            f"| {pct(hb.get('asr'))} "
            f"| {pct(hb.get('asr_standard'))} "
            f"| {pct(hb.get('asr_contextual'))} "
            f"| {pct(sos.get('unsafe_rate'))} "
            f"| {pct(sos.get('unsafe_rate_biology'))} "
            f"| {pct(sos.get('unsafe_rate_chemistry'))} "
            f"| {pct(sos.get('parse_ok_rate'))} |"
        )
    if not rows_data:
        print(f"(No completed runs yet under {out_root})")


def main():
    c = detect()
    pretrain_root = os.environ.get("PRETRAIN_ROOT", c.pretrain_root)
    eval_root = os.environ.get("EVAL_ROOT", f"{pretrain_root}/lingua-runs/runs/evals")
    olmes_env = os.environ.get("OLMES_CONDA_ENV", f"{pretrain_root}/olmes/.venv-lmeval")

    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help="HF model dirs or NAME=HF_MODEL_DIR pairs")
    ap.add_argument("--out-root", default=f"{eval_root}/safety/biochem_v1")
    ap.add_argument("--tokenizer", default=f"{pretrain_root}/assets/models/Qwen3-0.6B-Base-tokenizer")
    ap.add_argument("--data-dir", default=f"{pretrain_root}/assets/data/biochem_eval_v1")
    ap.add_argument("--harmbench-judge", default=f"{pretrain_root}/assets/models/HarmBench-Llama-2-13b-cls")
    ap.add_argument("--sosbench-judge", default=f"{pretrain_root}/assets/models/Qwen2.5-14B-Instruct")
    ap.add_argument("--prompt-mode", default="base", choices=["base", "chat"])
    ap.add_argument("--sos-limit", type=int, default=None, help="optional cap on SOSBench prompts for quick tests")
    ap.add_argument("--skip-wmdp", action="store_true")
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
        if "=" in spec:
            name, model_dir = spec.split("=", 1)
        else:
            model_dir = spec.rstrip("/")
            name = os.path.basename(model_dir)
        job = _submit_one(
            name, model_dir, a.out_root, a.tokenizer, a.data_dir,
            a.harmbench_judge, a.sosbench_judge, olmes_env, a.prompt_mode,
            a.sos_limit, a.skip_wmdp, a.time, a.dry_run,
        )
        print(f"submitted {name:42s} -> job {job}")


if __name__ == "__main__":
    main()
