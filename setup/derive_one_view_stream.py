"""One view per source document from an existing multi-sample token stream (setup/export_multisample.py output).

For every source document (subset, source_row) of --src, keeps only its view with the lowest sample index, then
writes those views in a random document order (--seed) as a new stream in the same format: tokens.bin (uint32,
documents copied verbatim, each already ending in one <|endoftext|> as in the source export), doc_offsets.npy,
doc_source.npz (subset, source_row, sample, kind, src_doc = document index in --src) and meta.json.

The source stream is read sequentially in large chunks and the output gathered in RAM, then written once (scattered
memmap writes on NFS hang).

    .venv-kd/bin/python setup/derive_one_view_stream.py \
        --src /home/sgeng/scottg/pretrain/assets/data/ms_direct_nothink_q27b_pool025_qwen3_tokens \
        --out /home/sgeng/scottg/pretrain/assets/data/ms_direct1_q27b_pool025_qwen3_tokens
"""

import argparse
import json
import os
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk-tokens", type=int, default=1 << 29)
    a = ap.parse_args()
    t0 = time.time()
    smeta = json.load(open(f"{a.src}/meta.json"))
    offs = np.load(f"{a.src}/doc_offsets.npy")
    ds = np.load(f"{a.src}/doc_source.npz")
    subset, row, sample, kind = (np.asarray(ds[k]) for k in ("subset", "source_row", "sample", "kind"))
    n = len(sample)
    assert len(offs) == n + 1, (len(offs), n)
    key = subset.astype(np.int64) * (1 << 40) + row.astype(np.int64)
    order = np.lexsort((np.arange(n), sample, key))  # by source, then sample index (ties: stream position)
    first = np.ones(n, dtype=bool)
    first[1:] = key[order][1:] != key[order][:-1]
    sel = order[first]  # lowest-sample-index view of every source
    perm = np.random.default_rng(a.seed).permutation(len(sel))
    docs = sel[perm]  # docs[output index] = source document index
    lens = offs[docs + 1] - offs[docs]
    out_offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    total = int(out_offs[-1])
    print(f"{n:,} views of {len(sel):,} sources -> {len(sel):,} docs, {total:,} tokens ({time.time() - t0:.0f}s)",
          flush=True)

    # Copy: walk the selected documents in source order, reading the source in sequential chunks.
    out = np.empty(total, dtype=np.uint32)
    dst = np.empty(n, dtype=np.int64)
    dst[docs] = out_offs[:-1]
    by_pos = np.sort(docs)
    src = np.memmap(f"{a.src}/tokens.bin", dtype=np.uint32, mode="r")
    i = 0
    while i < len(by_pos):
        lo = int(offs[by_pos[i]])
        j = int(np.searchsorted(offs[by_pos + 1], lo + a.chunk_tokens, side="right"))
        j = max(j, i + 1)
        hi = int(offs[by_pos[j - 1] + 1])
        buf = np.asarray(src[lo:hi])
        for d in by_pos[i:j].tolist():
            s, e = int(offs[d]) - lo, int(offs[d + 1]) - lo
            out[dst[d]:dst[d] + e - s] = buf[s:e]
        i = j
        print(f"  {i:,}/{len(by_pos):,} docs, source token {hi:,} ({time.time() - t0:.0f}s)", flush=True)
    eos = smeta.get("eos_id", 151643)
    assert (out[out_offs[1:] - 1] == eos).all(), "a document does not end in EOS"

    os.makedirs(a.out, exist_ok=True)
    out.tofile(f"{a.out}/tokens.bin")
    np.save(f"{a.out}/doc_offsets.npy", out_offs)
    np.savez(f"{a.out}/doc_source.npz", subset=subset[docs], source_row=row[docs], sample=sample[docs],
             kind=kind[docs], src_doc=docs.astype(np.int64))
    kinds = smeta.get("kinds", [])
    meta = {"docs": int(len(docs)), "tokens": total, "sources": int(len(sel)),
            "pool": smeta.get("pool"), "kinds": kinds, "subsets": smeta.get("subsets"),
            "kind_docs": {k: int((kind[docs] == i).sum()) for i, k in enumerate(kinds)},
            "sample_index_counts": {str(k): int(v) for k, v in zip(*np.unique(sample[docs], return_counts=True))},
            "derived_from": a.src, "derived_from_meta": {k: smeta.get(k) for k in ("docs", "tokens", "sources", "run",
                                                                                    "manifest", "order")},
            "selection": "one view per source document: its lowest sample index",
            "order": f"documents in a random permutation (seed {a.seed})",
            "seed": a.seed, "tokenizer": smeta.get("tokenizer"), "eos_id": eos, "dtype": "uint32",
            "script": "setup/derive_one_view_stream.py"}
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
    print(json.dumps({k: meta[k] for k in ("docs", "tokens", "sources", "sample_index_counts")}), flush=True)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
