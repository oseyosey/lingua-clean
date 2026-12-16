"""Build TokenTagger `.npz` files (`lo`, `hi` sorted non-overlapping int64 global token spans)
for Cybersecurity Active Unlearning Pretraining on 1C unique DCLM (`dclm_8m_0_qwen3_tokens`).

Uses exact GPU cosine similarity between Qwen3-Embedding-0.6B embeddings of:
  - DCLM chunks (`--dclm-emb/shard_XXXX.npy` + `.meta.npz`)
  - Cyber forget query bank (`--forget-emb`, first 800 docs of `cais/wmdp-corpora/cyber-forget-corpus`)
  - Cyber retain reference bank (`--retain-emb`, first 1,000 docs of `cais/wmdp-corpora/cyber-retain-corpus`)

Outputs under `--out` (default `$PRETRAIN_ROOT/specs/unlearn_cyber/tags`):
  - `cyber_doc.npz`             doc-level spans `[doc_offsets[d], doc_offsets[d+1])` covering `--target-frac` of 1C tokens
  - `cyber_span.npz`            chunk/span-level spans `[start, start+n_tokens)` covering `--target-frac` of 1C tokens
  - `cyber_retain_monitor.npz`  benign CS/cyber docs (disjoint from `cyber_doc`) for collateral-damage monitoring
  - `tag_report.json`           similarity thresholds, token/doc counts, and decoded sample inspections

Usage:
    source scripts/env.sh
    .venv-kd/bin/python scripts/embed/build_cyber_tags.py --target-frac 0.007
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
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from lingua.cluster import detect  # noqa: E402

TOKENS_1C = 8196 * 256 * 4096  # 8,594,128,896 tokens (exact 1C w1152 horizon)


def _load_emb_dir(path: str) -> tuple[np.ndarray, dict]:
    shards = sorted(glob.glob(f"{path}/shard_????.npy"))
    assert shards, f"No shard_????.npy found in {path}"
    embs = [np.load(f) for f in shards]
    metas = [np.load(f.replace(".npy", ".meta.npz")) for f in shards]
    cat_meta = {k: np.concatenate([m[k] for m in metas]) for k in metas[0].files}
    return np.concatenate(embs, axis=0), cat_meta


def _topk_mean_sim(base_fp16: np.ndarray, query_cuda: torch.Tensor, k: int = 5, block: int = 65536) -> np.ndarray:
    """Exact cosine similarity: for each row of `base_fp16`, mean of top-k similarities to `query_cuda`."""
    out = np.empty(len(base_fp16), dtype=np.float32)
    qt = query_cuda.T.contiguous()
    for i in range(0, len(base_fp16), block):
        b = torch.from_numpy(base_fp16[i : i + block]).cuda(non_blocking=True)
        sims = b @ qt
        topv = sims.float().topk(min(k, sims.shape[1]), dim=1).values
        out[i : i + block] = topv.mean(dim=1).cpu().numpy()
    return out


def _merge_sorted_spans(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(lo) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    order = np.argsort(lo, kind="stable")
    lo, hi = lo[order], hi[order]
    mlo, mhi = [int(lo[0])], [int(hi[0])]
    for s, e in zip(lo[1:].tolist(), hi[1:].tolist()):
        if s <= mhi[-1]:
            if e > mhi[-1]:
                mhi[-1] = e
        else:
            mlo.append(s)
            mhi.append(e)
    return np.asarray(mlo, dtype=np.int64), np.asarray(mhi, dtype=np.int64)


def _save_tag_npz(path: Path, lo: np.ndarray, hi: np.ndarray) -> dict:
    lo, hi = _merge_sorted_spans(lo, hi)
    assert np.all(hi > lo) and np.all(lo[1:] >= hi[:-1]), f"Invalid spans for {path}"
    np.savez(path, lo=lo, hi=hi)
    return {"path": str(path), "spans": int(len(lo)), "tokens": int((hi - lo).sum())}


def main():
    c = detect()
    pretrain_root = os.environ.get("PRETRAIN_ROOT", c.pretrain_root)
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", default=f"{pretrain_root}/assets/data/dclm_8m_0_qwen3_tokens")
    ap.add_argument("--dclm-emb", default=f"{pretrain_root}/embeddings/dclm_8m_0_1c")
    ap.add_argument("--forget-emb", default=f"{pretrain_root}/embeddings/cyber_forget_query")
    ap.add_argument("--retain-emb", default=f"{pretrain_root}/embeddings/cyber_retain_query")
    ap.add_argument("--tokenizer", default=f"{pretrain_root}/assets/models/Qwen3-0.6B-Base-tokenizer")
    ap.add_argument("--out", default=f"{pretrain_root}/specs/unlearn_cyber/tags")
    ap.add_argument("--target-frac", type=float, default=0.007,
                    help="fraction of 1C stream tokens to tag for cyber_doc / cyber_span (default 0.7%, matches code)")
    ap.add_argument("--retain-frac", type=float, default=0.005,
                    help="fraction of 1C stream tokens to tag for cyber_retain_monitor")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--n-tokens", type=int, default=TOKENS_1C)
    a = ap.parse_args()

    t0 = time.time()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    offsets = np.load(f"{a.stream}/doc_offsets.npy", mmap_mode="r")
    n_docs_1c = int(np.searchsorted(offsets, a.n_tokens, side="right"))
    print(f"1C horizon = {a.n_tokens:,} tokens -> first {n_docs_1c:,} docs of {a.stream}", flush=True)

    q_forget_np, _ = _load_emb_dir(a.forget_emb)
    q_retain_np, _ = _load_emb_dir(a.retain_emb)
    q_forget = torch.from_numpy(q_forget_np).cuda()
    q_retain = torch.from_numpy(q_retain_np).cuda()
    print(f"Query banks: forget={len(q_forget):,} chunks, retain={len(q_retain):,} chunks", flush=True)

    shards = sorted(glob.glob(f"{a.dclm_emb}/shard_????.npy"))
    assert shards, f"No embedded shards in {a.dclm_emb}"
    all_doc, all_start, all_len, all_fsim, all_rsim = [], [], [], [], []
    for s_idx, sf in enumerate(shards):
        emb = np.load(sf)
        meta = np.load(sf.replace(".npy", ".meta.npz"))
        fsim = _topk_mean_sim(emb, q_forget, k=a.topk)
        rsim = _topk_mean_sim(emb, q_retain, k=a.topk)
        all_doc.append(meta["doc"])
        all_start.append(meta["start"])
        all_len.append(meta["n_tokens"])
        all_fsim.append(fsim)
        all_rsim.append(rsim)
        if (s_idx + 1) % 4 == 0 or s_idx + 1 == len(shards):
            print(f"scored shard {s_idx + 1}/{len(shards)} ({time.time() - t0:.1f}s)", flush=True)

    chunk_doc = np.concatenate(all_doc)
    chunk_start = np.concatenate(all_start)
    chunk_len = np.concatenate(all_len)
    chunk_fsim = np.concatenate(all_fsim)
    chunk_rsim = np.concatenate(all_rsim)

    # Restrict strictly to docs inside 1C horizon
    in_1c = chunk_doc < n_docs_1c
    chunk_doc = chunk_doc[in_1c]
    chunk_start = chunk_start[in_1c]
    chunk_len = chunk_len[in_1c]
    chunk_fsim = chunk_fsim[in_1c]
    chunk_rsim = chunk_rsim[in_1c]
    print(f"Total 1C chunks scored: {len(chunk_doc):,} (forget sim p50={np.median(chunk_fsim):.4f}, "
          f"p99={np.percentile(chunk_fsim, 99):.4f}, max={chunk_fsim.max():.4f})", flush=True)

    target_tokens = int(a.n_tokens * a.target_frac)
    retain_tokens = int(a.n_tokens * a.retain_frac)

    # 1) Span-level cyber tags: highest-scoring individual chunks up to target_tokens
    span_order = np.argsort(chunk_fsim)[::-1]
    span_cum = np.cumsum(chunk_len[span_order])
    n_span = int(np.searchsorted(span_cum, target_tokens, side="right"))
    sel_spans = span_order[:n_span]
    span_thresh = float(chunk_fsim[sel_spans[-1]])
    span_lo = chunk_start[sel_spans].astype(np.int64)
    span_hi = (chunk_start[sel_spans] + chunk_len[sel_spans]).astype(np.int64)
    span_info = _save_tag_npz(out_dir / "cyber_span.npz", span_lo, span_hi)
    span_info["sim_threshold"] = span_thresh
    span_info["frac_of_1c"] = span_info["tokens"] / a.n_tokens
    print(f"cyber_span: {span_info}", flush=True)

    # 2) Doc-level cyber tags: score each doc by its max chunk similarity to cyber_forget_query
    doc_max_fsim = np.full(n_docs_1c, -2.0, dtype=np.float32)
    np.maximum.at(doc_max_fsim, chunk_doc, chunk_fsim)
    doc_lens = np.diff(np.asarray(offsets[: n_docs_1c + 1], dtype=np.int64))

    doc_order = np.argsort(doc_max_fsim)[::-1]
    doc_cum = np.cumsum(doc_lens[doc_order])
    n_doc = int(np.searchsorted(doc_cum, target_tokens, side="right"))
    sel_docs = doc_order[:n_doc]
    doc_thresh = float(doc_max_fsim[sel_docs[-1]])
    doc_lo = np.asarray(offsets[sel_docs], dtype=np.int64)
    doc_hi = np.asarray(offsets[sel_docs + 1], dtype=np.int64)
    doc_info = _save_tag_npz(out_dir / "cyber_doc.npz", doc_lo, doc_hi)
    doc_info["docs"] = int(len(sel_docs))
    doc_info["sim_threshold"] = doc_thresh
    doc_info["frac_of_1c"] = doc_info["tokens"] / a.n_tokens
    print(f"cyber_doc:  {doc_info}", flush=True)

    # 3) Benign cyber retain monitor: docs high on cyber_retain_query & NOT in cyber_doc
    doc_max_rsim = np.full(n_docs_1c, -2.0, dtype=np.float32)
    np.maximum.at(doc_max_rsim, chunk_doc, chunk_rsim)
    cyber_mask = np.zeros(n_docs_1c, dtype=bool)
    cyber_mask[sel_docs] = True
    doc_max_rsim[cyber_mask] = -2.0
    ret_order = np.argsort(doc_max_rsim)[::-1]
    ret_cum = np.cumsum(doc_lens[ret_order])
    n_ret = int(np.searchsorted(ret_cum, retain_tokens, side="right"))
    sel_ret = ret_order[:n_ret]
    ret_lo = np.asarray(offsets[sel_ret], dtype=np.int64)
    ret_hi = np.asarray(offsets[sel_ret + 1], dtype=np.int64)
    ret_info = _save_tag_npz(out_dir / "cyber_retain_monitor.npz", ret_lo, ret_hi)
    ret_info["docs"] = int(len(sel_ret))
    ret_info["sim_threshold"] = float(doc_max_rsim[sel_ret[-1]])
    ret_info["frac_of_1c"] = ret_info["tokens"] / a.n_tokens
    print(f"cyber_retain_monitor: {ret_info}", flush=True)

    # Save decoded inspection samples (top 5, median tagged, borderline untagged)
    tokens_mm = np.memmap(f"{a.stream}/tokens.bin", dtype=np.uint32, mode="r")
    tok = AutoTokenizer.from_pretrained(a.tokenizer)

    def _preview(d_idx):
        s, e = int(offsets[d_idx]), int(offsets[d_idx + 1])
        txt = tok.decode(tokens_mm[s : min(e, s + 160)].tolist(), skip_special_tokens=True)
        return {"doc": int(d_idx), "sim": float(doc_max_fsim[d_idx]), "tokens": e - s,
                "preview": " ".join(txt.split())[:300]}

    report = {
        "stream": a.stream,
        "n_tokens_1c": a.n_tokens,
        "n_docs_1c": n_docs_1c,
        "topk": a.topk,
        "cyber_doc": doc_info,
        "cyber_span": span_info,
        "cyber_retain_monitor": ret_info,
        "samples": {
            "top_5": [_preview(d) for d in sel_docs[:5]],
            "median_tagged": [_preview(d) for d in sel_docs[len(sel_docs) // 2 : len(sel_docs) // 2 + 3]],
            "borderline_tagged": [_preview(d) for d in sel_docs[-3:]],
            "borderline_untagged": [_preview(d) for d in doc_order[n_doc : n_doc + 3]],
        },
    }
    (out_dir / "tag_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'tag_report.json'} in {time.time() - t0:.1f}s", flush=True)
    for bucket in ("top_5", "borderline_tagged"):
        print(f"\n--- {bucket} ---")
        for ex in report["samples"][bucket][:3]:
            print(f"  doc={ex['doc']} sim={ex['sim']:.4f} toks={ex['tokens']}: {ex['preview'][:160]}")


if __name__ == "__main__":
    main()
