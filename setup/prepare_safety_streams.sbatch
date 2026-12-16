#!/bin/bash
# Build the bio / cyber safety streams (setup/prepare_safety_streams.py) on one CPU-only node.
#SBATCH --job-name=safety_streams
#SBATCH --account=dream
#SBATCH --partition=g3
#SBATCH --qos=g3_dream_high
#SBATCH --nodes=1
#SBATCH --cpus-per-task=136
#SBATCH --mem=700G
#SBATCH --time=04:00:00
#SBATCH --output=/home/sgeng/scottg/pretrain/logs/safety_streams/%x-%j.out
set -euo pipefail
cd /home/sgeng/scottg/pretrain/lingua-clean
for s in filtered unsafe heldout validate; do
  echo "=== $s $(date)"; .venv-kd/bin/python -W ignore setup/prepare_safety_streams.py $s --workers 128
done
echo "=== done $(date)"
