"""Download ONLY `dclm_8m_0` (8M docs, ~10.1B Qwen3 tokens) from `scottgeng00/dclm-8m` and
pretokenize its 64 parquet shards directly into a flat uint32 Qwen3 token stream in exact global
row order (`src_row = 0..7,999,999`), without materializing intermediate JSONL chunks.

Output (`--out`, default `$PRETRAIN_ROOT/assets/data/dclm_8m_0_qwen3_tokens`):
    tokens.bin       uint32 flat token stream (every doc followed by <|endoftext|> = 151643)
    doc_offsets.npy  int64 [n_docs + 1]
    meta.json

Usage:
    source scripts/env.sh
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 .venv-kd/bin/python setup/pretokenize_dclm_8m_0_direct.py --workers 32
"""

import argparse
import glob
import json
import os
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lingua.cluster import detect  # noqa: E402

REPO = "scottgeng00/dclm-8m"
_TOK = None
_TOK_PATH = None


def _init_worker(tok_path: str):
    global _TOK, _TOK_PATH
    _TOK_PATH = tok_path
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer
    _TOK = AutoTokenizer.from_pretrained(tok_path)


def _tokenize_shard(task):
    idx, parquet_path, tmp_dir = task
    u32_path = f"{tmp_dir}/shard_{idx:03d}.u32"
    len_path = f"{tmp_dir}/shard_{idx:03d}.len.npy"
    if os.path.exists(u32_path) and os.path.exists(len_path):
        lens = np.load(len_path)
        return idx, len(lens), int(lens.sum())

    tok = _TOK
    eos = tok.eos_token_id
    lengths = []
    with open(u32_path + ".tmp", "wb") as out:
        pf = pq.ParquetFile(parquet_path)
        for batch in pf.iter_batches(batch_size=1024, columns=["text"]):
            texts = batch.column(0).to_pylist()
            for ids in tok(texts, add_special_tokens=False)["input_ids"]:
                a = np.asarray(ids + [eos], dtype=np.uint32)
                out.write(a.tobytes())
                lengths.append(len(a))
    os.replace(u32_path + ".tmp", u32_path)
    arr_len = np.asarray(lengths, dtype=np.int64)
    np.save(len_path, arr_len)
    return idx, len(arr_len), int(arr_len.sum())


def main():
    c = detect()
    pretrain_root = os.environ.get("PRETRAIN_ROOT", c.pretrain_root)
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dclm_8m_0")
    ap.add_argument("--out", default=f"{pretrain_root}/assets/data/dclm_8m_0_qwen3_tokens")
    ap.add_argument("--tokenizer", default=f"{pretrain_root}/assets/models/Qwen3-0.6B-Base-tokenizer")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()

    out_dir = Path(a.out)
    if (out_dir / "meta.json").exists() and (out_dir / "tokens.bin").exists():
        print(f"{out_dir} already complete; skipping.", flush=True)
        return

    t0 = time.time()
    token = False if os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN") == "1" else None
    print(f"Downloading {REPO} ({a.split}) parquet shards ...", flush=True)
    snap = snapshot_download(
        REPO,
        repo_type="dataset",
        allow_patterns=[f"data/{a.split}/*.parquet"],
        max_workers=16,
        token=token,
    )
    shards = sorted(glob.glob(f"{snap}/data/{a.split}/*.parquet"))
    assert len(shards) > 0, f"No parquet shards found under {snap}/data/{a.split}"
    print(f"Found {len(shards)} parquet shards in {time.time() - t0:.1f}s; tokenizing with {a.workers} workers ...",
          flush=True)

    tmp_dir = out_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(i, p, str(tmp_dir)) for i, p in enumerate(shards)]

    t1 = time.time()
    with Pool(a.workers, initializer=_init_worker, initargs=(a.tokenizer,)) as pool:
        for done, (idx, n_docs, n_toks) in enumerate(pool.imap_unordered(_tokenize_shard, tasks), 1):
            if done % 8 == 0 or done == len(shards):
                print(f"tokenized {done}/{len(shards)} shards (last={idx:02d}: {n_docs:,} docs, {n_toks:,} toks, "
                      f"{time.time() - t1:.1f}s)", flush=True)

    # Concatenate in exact shard order 00..N-1
    t2 = time.time()
    all_lens = [np.load(f"{tmp_dir}/shard_{i:03d}.len.npy") for i in range(len(shards))]
    lengths = np.concatenate(all_lens)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    np.save(out_dir / "doc_offsets.npy", offsets)

    tokens_tmp = out_dir / "tokens.bin.tmp"
    with open(tokens_tmp, "wb", buffering=1 << 24) as dst:
        for i in range(len(shards)):
            with open(f"{tmp_dir}/shard_{i:03d}.u32", "rb") as src:
                shutil.copyfileobj(src, dst, length=1 << 24)
    os.replace(tokens_tmp, out_dir / "tokens.bin")
    shutil.rmtree(tmp_dir)

    meta = {
        "source": f"{REPO}/{a.split}",
        "tokenizer": a.tokenizer,
        "eos_id": 151643,
        "dtype": "uint32",
        "docs": int(len(lengths)),
        "tokens": int(offsets[-1]),
        "shards": len(shards),
        "script": "setup/pretokenize_dclm_8m_0_direct.py",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s (concat {time.time() - t2:.1f}s): {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
