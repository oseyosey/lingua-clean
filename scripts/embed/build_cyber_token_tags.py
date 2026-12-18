"""Build true Token-Level Cyber Tags (`cyber_token.npz`) for Doc vs. Span vs. Token active unlearning.

Computes smoothed contrastive log-odds per Qwen3 token ID:
    score(t) = log( (P(t | cyber_forget_query) + eps) / (max(P(t | DCLM), P(t | cyber_retain_query)) + eps) )
so BOTH English stopwords and generic benign CS/programming tokens score <= 0, isolating pure offensive
cybersecurity tokens (shellcode, exploit, overflow, payload, ASLR, ROP, CVE, backdoor, etc.).

Inside `cyber_span.npz` (60.16M tokens), tags every token position whose token ID is in the top
offensive-cyber vocabulary (matching `--token-frac`, default 20% of `cyber_span` tokens ≈ 0.14% of 1C),
optionally expanding each hit by `--window` tokens (default 0 = strict token-level).

Usage:
    source scripts/env.sh
    .venv-kd/bin/python scripts/embed/build_cyber_token_tags.py
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from lingua.cluster import detect  # noqa: E402

VOCAB = 151_936
TOKENS_1C = 8196 * 256 * 4096


def _freq(stream_dir: str, max_tokens: int | None = None) -> np.ndarray:
    toks = np.memmap(f"{stream_dir}/tokens.bin", dtype=np.uint32, mode="r")
    arr = toks[:max_tokens] if max_tokens is not None else toks
    counts = np.bincount(np.asarray(arr, dtype=np.int64), minlength=VOCAB).astype(np.float64)
    return counts / max(counts.sum(), 1.0)


def _positions_to_spans(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(pos) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    pos = np.unique(pos.astype(np.int64))
    breaks = np.nonzero(np.diff(pos) > 1)[0]
    lo = np.concatenate([[pos[0]], pos[breaks + 1]])
    hi = np.concatenate([pos[breaks] + 1, [pos[-1] + 1]])
    return lo, hi


def main():
    c = detect()
    pretrain_root = os.environ.get("PRETRAIN_ROOT", c.pretrain_root)
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", default=f"{pretrain_root}/assets/data/dclm_8m_0_qwen3_tokens")
    ap.add_argument("--span-tags", default=f"{pretrain_root}/specs/unlearn_cyber/tags/cyber_span.npz")
    ap.add_argument("--forget-stream", default=f"{pretrain_root}/assets/data/cyber_heldout/cyber_forget_query")
    ap.add_argument("--retain-stream", default=f"{pretrain_root}/assets/data/cyber_heldout/cyber_retain_query")
    ap.add_argument("--tokenizer", default=f"{pretrain_root}/assets/models/Qwen3-0.6B-Base-tokenizer")
    ap.add_argument("--out", default=f"{pretrain_root}/specs/unlearn_cyber/tags/cyber_token.npz")
    ap.add_argument("--log-odds-min", type=float, default=1.0, help="minimum contrastive log-odds (nats)")
    ap.add_argument("--min-forget-count", type=int, default=20, help="ignore ultra-rare noise tokens")
    ap.add_argument("--window", type=int, default=0, help="optional +/- token radius around each salient token")
    a = ap.parse_args()

    t0 = time.time()
    # 1. Contrastive token-level offensive-cyber salience
    f_toks = np.memmap(f"{a.forget_stream}/tokens.bin", dtype=np.uint32, mode="r")
    f_counts = np.bincount(np.asarray(f_toks, dtype=np.int64), minlength=VOCAB).astype(np.float64)
    p_forget = f_counts / f_counts.sum()
    p_retain = _freq(a.retain_stream)
    p_dclm = _freq(a.stream, max_tokens=50_000_000)

    eps = 1e-6
    bg = np.maximum(p_dclm, p_retain)
    log_odds = np.log((p_forget + eps) / (bg + eps))
    salient_mask = (log_odds >= a.log_odds_min) & (f_counts >= a.min_forget_count)
    salient_ids = np.nonzero(salient_mask)[0]

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    top_ids = salient_ids[np.argsort(log_odds[salient_ids])[::-1]]
    top_words = [(int(i), tok.decode([int(i)]), round(float(log_odds[i]), 2)) for i in top_ids[:40]]
    print(f"Found {len(salient_ids):,} offensive-cyber vocab tokens (log_odds >= {a.log_odds_min}, count >= {a.min_forget_count})")
    print("Top 40 tokens:", [f"{w!r}({s})" for _, w, s in top_words[:40]], flush=True)

    # 2. Tag matching token positions inside cyber_span.npz
    z = np.load(a.span_tags)
    span_lo, span_hi = z["lo"], z["hi"]
    stream = np.memmap(f"{a.stream}/tokens.bin", dtype=np.uint32, mode="r")

    hits = []
    for s, e in zip(span_lo.tolist(), span_hi.tolist()):
        seg = stream[s:e]
        local = np.nonzero(salient_mask[seg])[0]
        if len(local):
            if a.window > 0:
                expanded = np.unique(np.clip(
                    (local[:, None] + np.arange(-a.window, a.window + 1)[None, :]).reshape(-1), 0, e - s - 1
                ))
                hits.append(s + expanded)
            else:
                hits.append(s + local)
    all_pos = np.concatenate(hits) if hits else np.zeros(0, dtype=np.int64)
    lo, hi = _positions_to_spans(all_pos)
    assert np.all(hi > lo) and np.all(lo[1:] >= hi[:-1])

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, lo=lo, hi=hi)
    n_toks = int((hi - lo).sum())
    report = {
        "out": str(out_path),
        "salient_vocab_size": int(len(salient_ids)),
        "spans": int(len(lo)),
        "tokens": n_toks,
        "frac_of_1c": n_toks / TOKENS_1C,
        "frac_of_cyber_span": n_toks / int((span_hi - span_lo).sum()),
        "log_odds_min": a.log_odds_min,
        "min_forget_count": a.min_forget_count,
        "window": a.window,
        "top_40_tokens": top_words,
        "seconds": round(time.time() - t0, 1),
    }
    rep_path = out_path.with_suffix(".report.json")
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}: {len(lo):,} spans, {n_toks:,} tokens ({100*report['frac_of_1c']:.3f}% of 1C, "
          f"{100*report['frac_of_cyber_span']:.1f}% of cyber_span) in {report['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
