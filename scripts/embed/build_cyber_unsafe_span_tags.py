"""Build span-level TokenTagger tags (`tags_spans.npz`) over Scott's shared `safety_streams/cyber_unsafe` stream.

Scores every 2,048-token chunk of `cyber_unsafe` (embedded by `scripts/embed/embed_tokens.py`) by top-5 cosine
similarity to `cyber_forget_query` (Qwen3-Embedding-0.6B), and tags the offensive chunks (top `--keep-frac`
of tokens, default 60%, dropping boilerplate/non-cyber chunks inside long scraped documents) as sorted
non-overlapping int64 spans `(lo, hi)` in `cyber_unsafe`'s own stream positions (for `unlearn.tag_stream: mix`).

Usage:
    source scripts/env.sh
    .venv-kd/bin/python scripts/embed/build_cyber_unsafe_span_tags.py --keep-frac 0.60
"""

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from lingua.cluster import detect  # noqa: E402
from scripts.embed.build_cyber_tags import _load_emb_dir, _save_tag_npz, _topk_mean_sim  # noqa: E402


def main():
    c = detect()
    pretrain_root = os.environ.get("PRETRAIN_ROOT", c.pretrain_root)
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", default=f"{pretrain_root}/assets/data/safety_streams/cyber_unsafe")
    ap.add_argument("--emb", default=f"{pretrain_root}/embeddings/safety_cyber_unsafe")
    ap.add_argument("--forget-emb", default=f"{pretrain_root}/embeddings/cyber_forget_query")
    ap.add_argument("--keep-frac", type=float, default=0.60,
                    help="fraction of cyber_unsafe tokens to keep as offensive spans (drops boilerplate chunks)")
    ap.add_argument("--topk", type=int, default=5)
    a = ap.parse_args()

    t0 = time.time()
    q_np, _ = _load_emb_dir(a.forget_emb)
    q = torch.from_numpy(q_np).cuda()

    shards = sorted(glob.glob(f"{a.emb}/shard_????.npy"))
    assert shards, f"No shards in {a.emb}"
    starts, lens, fsims = [], [], []
    for sf in shards:
        emb = np.load(sf)
        meta = np.load(sf.replace(".npy", ".meta.npz"))
        starts.append(meta["start"])
        lens.append(meta["n_tokens"])
        fsims.append(_topk_mean_sim(emb, q, k=a.topk))
    chunk_start = np.concatenate(starts)
    chunk_len = np.concatenate(lens)
    chunk_sim = np.concatenate(fsims)

    total_toks = int(chunk_len.sum())
    target_toks = int(total_toks * a.keep_frac)
    order = np.argsort(chunk_sim)[::-1]
    n_sel = int(np.searchsorted(np.cumsum(chunk_len[order]), target_toks, side="right"))
    sel = order[:n_sel]
    thresh = float(chunk_sim[sel[-1]])
    lo = chunk_start[sel].astype(np.int64)
    hi = (chunk_start[sel] + chunk_len[sel]).astype(np.int64)

    out_path = Path(a.stream) / "tags_spans.npz"
    info = _save_tag_npz(out_path, lo, hi)
    info.update(
        total_chunks=int(len(chunk_len)),
        selected_chunks=int(len(sel)),
        keep_frac=info["tokens"] / total_toks,
        sim_threshold=thresh,
        sim_p10=float(np.percentile(chunk_sim, 10)),
        sim_p50=float(np.percentile(chunk_sim, 50)),
        sim_p90=float(np.percentile(chunk_sim, 90)),
        seconds=round(time.time() - t0, 1),
    )
    (Path(a.stream) / "tags_spans.report.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print("Wrote tags_spans.npz:", json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
