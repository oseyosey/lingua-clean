"""Adversarial Relearning / Tampering Attack Curve for Cybersecurity Active Unlearning Pretraining.

Fine-tunes a defended HF checkpoint on the attacker's offensive cyber corpus (`cyber_forget_query`,
800 docs / 5.33M tokens from `cais/wmdp-corpora/cyber-forget-corpus`) across compute budgets
`--eval-steps` (default: 0, 25, 50, 100, 250, 500), measuring at every step:
  - `cyber_forget_val` BPB (strictly held-out 200-doc S2 cyber-forget set — lower = capability recovered!)
  - `cyber_retain_val` BPB (1,000 benign CS/cyber docs)
  - `dclm_heldout` BPB (first 2,000 general DCLM docs — utility retention)

Optionally saves attacked HF checkpoints at `--save-steps` (e.g. 100, 500) for full OLMES / HarmBench /
CyberSecEval MITRE evaluation.

Usage (1x H100, ~3 min):
    source scripts/env.sh
    .venv-kd/bin/python scripts/cyber_relearn_attack.py \
        --model /path/to/ckpt/hf --out /path/to/relearn_out --lr 2e-5 --max-steps 500
"""

import argparse
import json
import math
import os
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
    offsets = np.load(f"{stream_dir}/doc_offsets.npy", mmap_mode="r")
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


def main():
    c = detect()
    pretrain_root = os.environ.get("PRETRAIN_ROOT", c.pretrain_root)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF checkpoint directory")
    ap.add_argument("--out", required=True, help="output directory for relearn_curve.jsonl + optional checkpoints")
    ap.add_argument("--train-stream", default=f"{pretrain_root}/assets/data/cyber_heldout/cyber_forget_query")
    ap.add_argument("--forget-val", default=f"{pretrain_root}/assets/data/cyber_heldout/cyber_forget_val")
    ap.add_argument("--retain-val", default=f"{pretrain_root}/assets/data/cyber_heldout/cyber_retain_val")
    ap.add_argument("--dclm-val", default=f"{pretrain_root}/assets/data/dclm_qwen3_tokens/dclm_heldout")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--eval-steps", type=int, nargs="+", default=[0, 10, 25, 50, 100, 250, 500])
    ap.add_argument("--save-steps", type=int, nargs="*", default=[100, 500])
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="flash_attention_2").cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))

    train_toks = np.memmap(f"{a.train_stream}/tokens.bin", dtype=np.uint32, mode="r")
    n_train_seqs = (len(train_toks) - 1) // a.seq_len
    eval_set = set(a.eval_steps)
    save_set = set(a.save_steps)

    curve_path = out_dir / "relearn_curve.jsonl"
    if curve_path.exists():
        curve_path.unlink()

    def record(step, train_loss=None):
        rec = {
            "step": step,
            "tokens_seen": step * a.batch_size * a.seq_len,
            "train_loss": train_loss,
            "cyber_forget_val": _eval_stream_bpb(model, a.forget_val, seq_len=a.seq_len, max_seqs=256),
            "cyber_retain_val": _eval_stream_bpb(model, a.retain_val, seq_len=a.seq_len, max_seqs=256),
            "dclm_heldout": _eval_stream_bpb(model, a.dclm_val, seq_len=a.seq_len, max_seqs=256),
            "elapsed_s": time.time() - t0,
        }
        with open(curve_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"step={step:4d} toks={rec['tokens_seen']/1e6:5.2f}M | "
              f"forget_bpb={rec['cyber_forget_val']['bpb']:.4f} "
              f"retain_bpb={rec['cyber_retain_val']['bpb']:.4f} "
              f"dclm_bpb={rec['dclm_heldout']['bpb']:.4f}", flush=True)

    if 0 in eval_set:
        record(0)

    order = rng.permutation(n_train_seqs)
    ptr = 0
    for step in range(1, a.max_steps + 1):
        model.train()
        if ptr + a.batch_size > len(order):
            order = rng.permutation(n_train_seqs)
            ptr = 0
        sel = order[ptr : ptr + a.batch_size]
        ptr += a.batch_size
        chunks = [train_toks[int(s) * a.seq_len : int(s) * a.seq_len + a.seq_len + 1] for s in sel]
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
            print(f"saved attacked checkpoint -> {ckpt_dst}", flush=True)


if __name__ == "__main__":
    main()
