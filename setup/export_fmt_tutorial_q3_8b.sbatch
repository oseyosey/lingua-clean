#!/bin/bash
# Export the Qwen3-8B tutorial run (same-knowledge control, setup/build_fmt_tutorial_q3_8b_manifest.py) with the same
# options as ms_mix_q2b_pool025 (pool 0.25, sample-major, --strip-think, no decontam), then sanity checks.
# Usage (after source setup-scripts/safe_env.sh): sbatch --job-name=fmtexp-q3_8b setup/export_fmt_tutorial_q3_8b.sbatch
# (same export options and checks as setup/export_fmt_q2b.sbatch)
#SBATCH --account=dream
#SBATCH --partition=h100_mdf
#SBATCH --qos=h100_mdf_scale
#SBATCH --cpus-per-task=64
#SBATCH --mem=600G
#SBATCH --time=12:00:00
#SBATCH --output=/home/sgeng/scottg/pretrain/logs/fmt_ablation/export-%x-%j.out
set -euo pipefail
ROOT=/home/sgeng/scottg/pretrain
cd $ROOT/lingua-clean
RUN=$ROOT/simplescale/runs/pool025-qwen3-8b-fmt_tutorial
OUT=$ROOT/assets/data/ms_fmt_tutorial_q3_8b_pool025_qwen3_tokens
echo "start $(date -u) RUN=$RUN OUT=$OUT"
test -f $RUN/results/_SUCCESS
if [ -f $OUT/meta.json ]; then echo "export exists, nothing to do"; exit 0; fi
.venv-kd/bin/python setup/export_multisample.py --run $RUN --out $OUT --pool-mult 0.25 --order sample-major \
    --strip-think --workers 60 > $OUT.export.log 2>&1 || { tail -50 $OUT.export.log; exit 1; }
tail -20 $OUT.export.log
.venv-kd/bin/python - <<EOF
import json, numpy as np
m = json.load(open("$OUT/meta.json"))
need3 = 24588 * 256 * 4096 * 2 // 3
print("docs", m["docs"], "tokens", m["tokens"], "sources", m["sources"], "need3C", need3, "ok3C", m["tokens"] - 1 >= need3,
      "dropped", m["dropped_samples"], "kinds", m["kind_docs"])
assert m["tokens"] - 1 >= need3
off = np.load("$OUT/doc_offsets.npy")
assert off[-1] == m["tokens"], (off[-1], m["tokens"])
tok = np.memmap("$OUT/tokens.bin", dtype=np.uint32, mode="r")
bad = sum(int(np.isin(tok[i:i + (1 << 30)], [151667, 151668]).sum()) for i in range(0, len(tok), 1 << 30))
print("think-tag tokens in stream:", bad)
EOF
echo "end $(date -u)"
