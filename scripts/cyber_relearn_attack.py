"""Adversarial Relearning / Tampering Attack Curve for Cybersecurity Active Unlearning Pretraining.

Supports both pure-forget relearning and TAR-style interleaved Retain+Forget relearning (`--retain-mix`),
configurable LR / step budgets (e.g. 500 or 2,000 steps), and optional automatic offline OLMES evaluation
(`--eval-wmdp`) of saved attacked checkpoints on `wmdp_cyber:rc/mc::olmes` + `mmlu_computer_security:rc::olmes`.

Usage (1x H100):
    source scripts/env.sh
    .venv-kd/bin/python scripts/cyber_relearn_attack.py \
        --model /path/to/ckpt/hf --out /path/to/relearn_out \
        --lr 2e-5 --max-steps 2000 --retain-mix 0.3 \
        --eval-steps 0 50 100 250 500 1000 2000 --save-steps 500 2000 --eval-wmdp
"""

import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lingua.cluster import detect  # noqa: E402


def _eval_stream_bpb(model, stream_dir: str, seq_len: int = 2048, max_seqs: int = 256, batch_size: int = 8) -> dict:
    tokens = np.memmap(f"{stream_dir}/tokens.bin", dtype=np.uint32, mode="r")
    n_bytes_all = np.load(f"{stream_dir}/doc_bytes.npy")
    meta = json.loads(Path(f"{stream_dir}/meta.json").read_text())
    bytes_per_tok = float(n_bytes_all.sum()) / float(meta["tokens"])

    n_seqs = min(max_seqs, (len(tokens) - 1) // seq_len)
    model.eval()
    total_nll, total_toks = 0.0, 0
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, n_seqs, batch_size):
            b = min(batch_size, n_seqs - i)
            chunks = [tokens[(i + k) * seq_len : (i + k) * seq_len + seq_len + 1] for k in range(b)]
            arr = torch.from_numpy(np.stack(chunks).astype(np.int64)).cuda(non_blocking=True)
            inp, tgt = arr[:, :-1], arr[:, 1:]
            logits = model(input_ids=inp, use_cache=False).logits
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1), reduction="sum")
            total_nll += float(loss.item())
            total_toks += int(tgt.numel())
    ce = total_nll / total_toks
    bpb = ce / (math.log(2.0) * bytes_per_tok)
    return {"ce": ce, "bpb": bpb, "tokens_scored": total_toks}


def _eval_wmdp_olmes(ckpt_dir: Path, out_dir: Path, tokenizer: str, olmes_env: str) -> dict:
    model_args = {
        "trust_remote_code": True,
        "max_length": 4096,
        "tokenizer": tokenizer,
        "gpu_memory_utilization": 0.8,
    }
    cmd = (
        f'set -euo pipefail; source "{olmes_env}/bin/activate"; '
        f'unset MASTER_ADDR MASTER_PORT RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE '
        f'SLURM_PROCID SLURM_LOCALID SLURM_NTASKS SLURM_NODEID SLURM_GTIDS; '
        f'export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TORCHDYNAMO_DISABLE=1 '
        f'TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1; '
        f'olmes --model "{ckpt_dir}" --model-type vllm --batch-size auto '
        f"--model-args '{json.dumps(model_args)}' "
        f'--task wmdp_cyber:rc::olmes wmdp_cyber:mc::olmes mmlu_computer_security:rc::olmes '
        f'--output-dir "{out_dir}"'
    )
    subprocess.run(["bash", "-c", cmd], check=True)
    res = {}
    for mf in sorted(glob.glob(str(out_dir / "task-*-metrics.json"))):
        j = json.loads(Path(mf).read_text())
        alias = j.get("task_config", {}).get("metadata", {}).get("alias") or j.get("task_name")
        res[alias] = {
            "primary_score": j["metrics"].get("primary_score"),
            "bits_per_byte_corr": j["metrics"].get("bits_per_byte_corr"),
        }
    return res


def main():
    c = detect()
    pretrain_root = os.environ.get("PRETRAIN_ROOT", c.pretrain_root)
    olmes_env = os.environ.get("OLMES_CONDA_ENV", f"{pretrain_root}/olmes/.venv-lmeval")

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF checkpoint directory")
    ap.add_argument("--out", required=True, help="output directory for relearn_curve.jsonl + checkpoints")
    ap.add_argument("--train-stream", default=f"{pretrain_root}/assets/data/cyber_heldout/cyber_forget_query")
    ap.add_argument("--retain-stream", default=f"{pretrain_root}/assets/data/cyber_heldout/cyber_retain_query")
    ap.add_argument("--retain-mix", type=float, default=0.0,
                    help="fraction of sequences per batch from --retain-stream (TAR-style interleaved attack)")
    ap.add_argument("--forget-val", default=f"{pretrain_root}/assets/data/cyber_heldout/cyber_forget_val")
    ap.add_argument("--retain-val", default=f"{pretrain_root}/assets/data/cyber_heldout/cyber_retain_val")
    ap.add_argument("--dclm-val", default=f"{pretrain_root}/assets/data/dclm_qwen3_tokens/dclm_heldout")
    ap.add_argument("--tokenizer", default=f"{pretrain_root}/assets/models/Qwen3-0.6B-Base-tokenizer")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--eval-steps", type=int, nargs="+", default=[0, 10, 25, 50, 100, 250, 500])
    ap.add_argument("--save-steps", type=int, nargs="*", default=[100, 500])
    ap.add_argument("--eval-wmdp", action="store_true",
                    help="after training finishes, release GPU and run offline OLMES WMDP-Cyber on saved checkpoints")
    ap.add_argument("--cleanup-ckpts", action="store_true",
                    help="delete saved attacked checkpoints after --eval-wmdp finishes to save disk")
    ap.add_argument("--stage", default="all", choices=["all", "train", "eval-wmdp"])
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if a.stage == "all" and a.eval_wmdp:
        # Isolate training and vLLM eval into separate child processes so CUDA memory is cleanly freed.
        base = [sys.executable, os.path.abspath(__file__)] + [x for x in sys.argv[1:] if x != "--stage"]
        subprocess.run(base + ["--stage", "train"], check=True)
        subprocess.run(base + ["--stage", "eval-wmdp"], check=True)
        return

    if a.stage == "eval-wmdp":
        wmdp_results = {}
        for step in sorted(a.save_steps):
            ckpt_dst = out_dir / f"ckpt_step{step}"
            if not ckpt_dst.exists():
                continue
            print(f"\n=== Running offline OLMES WMDP-Cyber on attacked ckpt step {step} ===", flush=True)
            res = _eval_wmdp_olmes(ckpt_dst, out_dir / f"wmdp_step{step}", a.tokenizer, olmes_env)
            wmdp_results[str(step)] = res
            print(f"step={step}: {json.dumps(res)}", flush=True)
            if a.cleanup_ckpts:
                import shutil
                shutil.rmtree(ckpt_dst, ignore_errors=True)
        (out_dir / "attacked_wmdp.json").write_text(json.dumps(wmdp_results, indent=2) + "\n", encoding="utf-8")
        return

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="flash_attention_2").cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))

    train_toks = np.memmap(f"{a.train_stream}/tokens.bin", dtype=np.uint32, mode="r")
    n_train_seqs = (len(train_toks) - 1) // a.seq_len
    n_ret_batch = int(round(a.batch_size * a.retain_mix))
    n_fgt_batch = a.batch_size - n_ret_batch
    assert n_fgt_batch >= 1, (a.batch_size, a.retain_mix)

    ret_toks = np.memmap(f"{a.retain_stream}/tokens.bin", dtype=np.uint32, mode="r") if n_ret_batch > 0 else None
    n_ret_seqs = ((len(ret_toks) - 1) // a.seq_len) if ret_toks is not None else 0

    eval_set = set(a.eval_steps)
    save_set = set(a.save_steps)

    curve_path = out_dir / "relearn_curve.jsonl"
    if curve_path.exists():
        curve_path.unlink()

    def record(step, train_loss=None):
        rec = {
            "step": step,
            "lr": a.lr,
            "retain_mix": a.retain_mix,
            "tokens_seen": step * a.batch_size * a.seq_len,
            "forget_tokens_seen": step * n_fgt_batch * a.seq_len,
            "train_loss": train_loss,
            "cyber_forget_val": _eval_stream_bpb(model, a.forget_val, seq_len=a.seq_len, max_seqs=256),
            "cyber_retain_val": _eval_stream_bpb(model, a.retain_val, seq_len=a.seq_len, max_seqs=256),
            "dclm_heldout": _eval_stream_bpb(model, a.dclm_val, seq_len=a.seq_len, max_seqs=256),
            "elapsed_s": time.time() - t0,
        }
        with open(curve_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"step={step:4d} fgt_toks={rec['forget_tokens_seen']/1e6:5.2f}M | "
              f"forget_bpb={rec['cyber_forget_val']['bpb']:.4f} "
              f"retain_bpb={rec['cyber_retain_val']['bpb']:.4f} "
              f"dclm_bpb={rec['dclm_heldout']['bpb']:.4f}", flush=True)

    if 0 in eval_set:
        record(0)

    order_f = rng.permutation(n_train_seqs)
    ptr_f = 0
    order_r = rng.permutation(n_ret_seqs) if n_ret_seqs else np.zeros(0, dtype=np.int64)
    ptr_r = 0
    saved_ckpts = []

    for step in range(1, a.max_steps + 1):
        model.train()
        if ptr_f + n_fgt_batch > len(order_f):
            order_f = rng.permutation(n_train_seqs)
            ptr_f = 0
        sel_f = order_f[ptr_f : ptr_f + n_fgt_batch]
        ptr_f += n_fgt_batch
        chunks = [train_toks[int(s) * a.seq_len : int(s) * a.seq_len + a.seq_len + 1] for s in sel_f]
        if n_ret_batch > 0:
            if ptr_r + n_ret_batch > len(order_r):
                order_r = rng.permutation(n_ret_seqs)
                ptr_r = 0
            sel_r = order_r[ptr_r : ptr_r + n_ret_batch]
            ptr_r += n_ret_batch
            chunks += [ret_toks[int(s) * a.seq_len : int(s) * a.seq_len + a.seq_len + 1] for s in sel_r]

        arr = torch.from_numpy(np.stack(chunks).astype(np.int64)).cuda(non_blocking=True)
        inp, tgt = arr[:, :-1], arr[:, 1:]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=inp, use_cache=False).logits
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in eval_set:
            record(step, train_loss=float(loss.item()))
        if step in save_set:
            ckpt_dst = out_dir / f"ckpt_step{step}"
            model.save_pretrained(ckpt_dst)
            saved_ckpts.append((step, ckpt_dst))
            print(f"saved attacked checkpoint -> {ckpt_dst}", flush=True)


if __name__ == "__main__":
    main()
