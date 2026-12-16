#!/bin/bash
# Embed the 1C prefix of dclm_8m_0_qwen3_tokens with Qwen3-Embedding-0.6B across a 32-GPU H100 array.
# Usage:
#   source scripts/env.sh
#   sbatch --array=0-31 scripts/embed/embed_dclm_1c_array.sbatch [N_DOCS]
#SBATCH --job-name=embed_dclm1c
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=160G
#SBATCH --time=02:00:00

set -euo pipefail
ROOT_DIR="${ROOT_DIR:-/home/oscaryinn/gacha-pre-training/lingua-clean}"
cd "${ROOT_DIR}"
source "${ROOT_DIR}/scripts/env.sh"

N_DOCS="${1:-}"
N_SHARDS="${N_SHARDS:-32}"
STREAM="${PRETRAIN_ROOT}/assets/data/dclm_8m_0_qwen3_tokens"
OUT="${PRETRAIN_ROOT}/embeddings/dclm_8m_0_1c"
mkdir -p "${OUT}"

export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1

EXTRA=()
if [ -n "${N_DOCS}" ]; then
    EXTRA+=(--docs "${N_DOCS}")
fi

"${ROOT_DIR}/.venv-kd/bin/python" scripts/embed/embed_tokens.py \
    --stream "${STREAM}" \
    --out "${OUT}" \
    --shard "${SLURM_ARRAY_TASK_ID}" \
    --num-shards "${N_SHARDS}" \
    "${EXTRA[@]}"
