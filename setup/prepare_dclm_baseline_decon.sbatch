#!/bin/bash
# Tokenize step of setup/prepare_dclm_baseline_decon.py: one CPU-only node per array task.
#   source scripts/env.sh && sbatch -q "$SLURM_HIGH_QOS" --array=0-3 setup/prepare_dclm_baseline_decon.sbatch
#SBATCH --job-name=dclm_decon_tok
#SBATCH --nodes=1
#SBATCH --cpus-per-task=136
#SBATCH --mem=700G
#SBATCH --time=04:00:00
#SBATCH --output=/home/sgeng/scottg/pretrain/logs/dclm_decon/%x-%A_%a.out
set -euo pipefail
cd /home/sgeng/scottg/pretrain/lingua-clean
.venv-kd/bin/python -W ignore setup/prepare_dclm_baseline_decon.py tokenize --task "$SLURM_ARRAY_TASK_ID" \
    --ntasks "$SLURM_ARRAY_TASK_COUNT" --workers 128
