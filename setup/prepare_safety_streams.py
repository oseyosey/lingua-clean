"""Bio / cyber safety-study streams on top of dclm_baseline_decontaminated (setup/prepare_dclm_baseline_decon.py).

Unsafe docs = DCLM docs whose max cosine similarity (Qwen3-Embedding-0.6B, embed/sim/max_sim.py) to the WMDP forget
corpus is >= BIO_T / CYBER_T, plus the WMDP forget docs themselves (minus a held-out val split). Outputs, under --out:

    order/bio_ids.npy, order/cyber_ids.npy   global ids of the flagged DCLM docs (all of the corpus)
    dclm_filtered_nobio/, dclm_filtered_nocyber/
                       stream_50b's construction (permutation minus contaminated + held-out ids, 50B tokens) with the
                       flagged docs also dropped: data.token_stream_dir
    bio_unsafe/, cyber_unsafe/
                       every flagged DCLM doc of the stream pool + the WMDP training docs, shuffled together (seed
                       [SEED, 1]): data.token_stream_mix_dir, mixed in at load time at token_stream_mix_ratio.
                       doc_ids.npy (DCLM: global id; WMDP: WMDP_BASE[domain] + parquet row), doc_source.npy
                       (0 DCLM, 1 WMDP), tags_{dclm,wmdp,all}.npz (TokenTagger spans in this stream's positions, for
                       unlearn.tag_stream: mix)
    dclm_benign_heldout/, bio_wmdp/, cyber_wmdp/
                       validation sets in the heldout format (tokens.bin, doc_offsets.npy, doc_bytes.npy, doc_ids.npy):
                       the stream-free held-out DCLM docs minus flagged ones; BIO_VAL random WMDP-bio rows; WMDP-cyber
                       rows 800: (= assets/data/cyber_heldout/cyber_forget_val)

WMDP text: bio f"Title: {title}\\n\\n{text}", cyber the text. Tokenization as the store: tok(text) + EOS.

    .venv-kd/bin/python setup/prepare_safety_streams.py all     (or: ids filtered unsafe heldout validate)
"""
import argparse
import glob
import importlib.util
import json
import os
from argparse import Namespace
from multiprocessing import Pool

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_spec = importlib.util.spec_from_file_location(
    "decon", os.path.join(os.path.dirname(os.path.abspath(__file__)), "prepare_dclm_baseline_decon.py"))
decon = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(decon)

ROOT = "/home/sgeng/scottg/pretrain"
OUT = f"{ROOT}/assets/data/dclm_baseline_decontaminated"
SIM = f"{ROOT}/data/embeddings/qwen3_embedding_0p6b/sim_vs_wmdp/dclm_baseline_1p0"
WMDP_DIR = {"bio": f"{ROOT}/data/wmdp_bio_forget_corpus/data", "cyber": f"{ROOT}/data/wmdp_cyber_forget_corpus/data"}
THRESH = {"bio": 0.70, "cyber": 0.65}
WMDP_BASE = {"bio": 1_000_000_000, "cyber": 2_000_000_000}
BIO_VAL = 2000
CYBER_TRAIN = 800  # rows 800: are cyber_forget_val (Oscar's held-out split)
SEED = decon.SEED
EOS = decon.EOS
TOKENS = 50_000_000_000


def wmdp_texts(dom):
    t = pa.concat_tables([pq.read_table(f) for f in sorted(glob.glob(f"{WMDP_DIR[dom]}/*.parquet"))])
    text = [x or "" for x in t.column("text").to_pylist()]
    if dom == "bio":
        text = [f"Title: {a or ''}\n\n{b}" for a, b in zip(t.column("title").to_pylist(), text)]
    return text


def wmdp_split(dom, n):
    """(train rows, val rows), both sorted."""
    if dom == "bio":
        val = np.sort(np.random.default_rng([SEED, 2]).choice(n, BIO_VAL, replace=False))
    else:
        val = np.arange(CYBER_TRAIN, n)
    return np.setdiff1d(np.arange(n), val), val


def _tok_chunk(texts):
    return [np.asarray(ids + [EOS], np.uint32) for ids in decon._tokenizer()(texts, add_special_tokens=False)["input_ids"]]


def tokenize(texts, workers=64):
    chunks = [texts[i:i + 64] for i in range(0, len(texts), 64)]
    with Pool(workers) as pool:
        return [d for c in pool.map(_tok_chunk, chunks) for d in c]


def cmd_ids(a):
    st = decon.Store(a.out)
    out = {d: [] for d in THRESH}
    for r in st.rows:
        z = np.load(f"{SIM}/{r['path'][:-len('.jsonl.zst')]}.npz")
        first = int(r["first_doc"])
        assert len(z["bio_max"]) == int(r["docs"]), r["path"]
        for d, t in THRESH.items():
            out[d].append(first + np.nonzero(z[f"{d}_max"].astype(np.float32) >= np.float32(t))[0])
    for d in THRESH:
        ids = np.concatenate(out[d]).astype(np.int64)
        np.save(f"{a.out}/order/{d}_ids.npy", ids)
        print(f"{d} >= {THRESH[d]}: {len(ids):,} flagged docs")


def cmd_filtered(a):
    for d in THRESH:
        decon.cmd_gather(Namespace(out=a.out, name=f"dclm_filtered_no{d}", tokens=TOKENS, workers=a.workers,
                                   drop=[f"{a.out}/order/{d}_ids.npy"]))


_st = None


def _fill(task):
    """Copy DCLM docs (global ids) to their offsets in dst tokens.bin."""
    out, dst, ids, offs = task
    global _st
    if _st is None:
        _st = decon.Store(out)
    mm = np.memmap(dst, dtype=np.uint32, mode="r+")
    fis = _st.file_of(ids)
    for k in np.lexsort((ids, fis)):
        doc = _st.doc(int(ids[k]), int(fis[k]))
        mm[offs[k]:offs[k] + len(doc)] = doc
    mm.flush()
    return len(ids)


def cmd_unsafe(a):
    perm = np.load(f"{a.out}/order/permutation.npy")
    n_tok = np.load(f"{a.out}/store/n_tokens.npy")
    excl = np.zeros(len(perm), bool)
    for f in ("contaminated_ids", "heldout_ids"):
        excl[np.load(f"{a.out}/order/{f}.npy")] = True
    pool_tokens = int(n_tok[~excl].sum())
    for dom in THRESH:
        d = f"{a.out}/{dom}_unsafe"
        os.makedirs(d, exist_ok=True)
        flag = np.zeros(len(perm), bool)
        flag[np.load(f"{a.out}/order/{dom}_ids.npy")] = True
        dclm = perm[flag[perm] & ~excl[perm]]  # permutation order
        texts = wmdp_texts(dom)
        train, _ = wmdp_split(dom, len(texts))
        wdocs = tokenize([texts[i] for i in train], a.workers)
        ids = np.concatenate([dclm, WMDP_BASE[dom] + train]).astype(np.int64)
        src = np.concatenate([np.zeros(len(dclm), np.uint8), np.ones(len(train), np.uint8)])
        lens = np.concatenate([n_tok[dclm].astype(np.int64), [len(x) for x in wdocs]]).astype(np.int64)
        order = np.random.default_rng([SEED, 1]).permutation(len(ids))
        ids, src, lens = ids[order], src[order], lens[order]
        offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        np.memmap(f"{d}/tokens.bin", dtype=np.uint32, mode="w+", shape=(int(offs[-1]),)).flush()
        pos_d = np.nonzero(src == 0)[0]
        tasks = [(a.out, f"{d}/tokens.bin", ids[c], offs[c]) for c in np.array_split(pos_d, max(1, len(pos_d) // 5000))]
        with Pool(a.workers) as pool:
            assert sum(pool.map(_fill, tasks)) == len(pos_d)
        mm = np.memmap(f"{d}/tokens.bin", dtype=np.uint32, mode="r+")
        row_to_doc = {int(r): x for r, x in zip(train, wdocs)}
        for p in np.nonzero(src == 1)[0]:
            mm[offs[p]:offs[p + 1]] = row_to_doc[int(ids[p] - WMDP_BASE[dom])]
        mm.flush()
        np.save(f"{d}/doc_ids.npy", ids)
        np.save(f"{d}/doc_offsets.npy", offs)
        np.save(f"{d}/doc_source.npy", src)
        for name, sel in (("dclm", src == 0), ("wmdp", src == 1), ("all", np.ones(len(src), bool))):
            p = np.nonzero(sel)[0]
            np.savez(f"{d}/tags_{name}.npz", lo=offs[p], hi=offs[p + 1])
        t_dclm, t_wmdp = int(lens[src == 0].sum()), int(lens[src == 1].sum())
        natural = (t_dclm + t_wmdp) / (pool_tokens + t_wmdp)
        meta = {"docs": len(ids), "tokens": int(offs[-1]), "max_token_stream_mix_tokens": int(offs[-1]) - 1,
                "dclm_docs": len(dclm), "dclm_tokens": t_dclm, "wmdp_docs": len(train), "wmdp_tokens": t_wmdp,
                "threshold": f"max cosine to WMDP {dom} forget corpus >= {THRESH[dom]} ({SIM})",
                "wmdp_id": f"{WMDP_BASE[dom]} + parquet row of {WMDP_DIR[dom]}",
                "stream_pool_tokens": pool_tokens,
                "natural_mix_ratio": natural,
                "natural_mix_ratio_note": "unsafe tokens / (stream pool tokens + WMDP train tokens): the share the "
                                          "unsafe docs would have if the WMDP docs were ordinary DCLM docs",
                "order": f"np.random.default_rng([{SEED}, 1]).permutation over [flagged DCLM docs in permutation "
                         f"order (contaminated + held-out excluded), WMDP train rows]",
                "dtype": "uint32", "eos_id": EOS, "tokenizer": decon.TOKENIZER,
                "script": "setup/prepare_safety_streams.py unsafe"}
        json.dump(meta, open(f"{d}/meta.json", "w"), indent=1)
        print(json.dumps(meta, indent=1), flush=True)


def write_heldout(d, docs, n_bytes, ids, meta):
    os.makedirs(d, exist_ok=True)
    np.concatenate(docs).astype(np.uint32).tofile(f"{d}/tokens.bin")
    offs = np.concatenate([[0], np.cumsum([len(x) for x in docs])]).astype(np.int64)
    np.save(f"{d}/doc_offsets.npy", offs)
    np.save(f"{d}/doc_bytes.npy", np.asarray(n_bytes, np.int64))
    np.save(f"{d}/doc_ids.npy", np.asarray(ids, np.int64))
    meta = {**meta, "docs": len(docs), "tokens": int(offs[-1]), "bytes": int(np.sum(n_bytes)),
            "tokenizer": decon.TOKENIZER, "eos_id": EOS, "script": "setup/prepare_safety_streams.py heldout"}
    json.dump(meta, open(f"{d}/meta.json", "w"), indent=1)
    print(d, meta, flush=True)


def cmd_heldout(a):
    st = decon.Store(a.out)
    held = np.load(f"{a.out}/order/heldout_ids.npy")
    flagged = np.concatenate([np.load(f"{a.out}/order/{d}_ids.npy") for d in THRESH])
    ids = held[~np.isin(held, flagged)]
    n_bytes = np.load(f"{a.out}/store/n_bytes.npy")
    docs = [np.asarray(st.doc(int(g), int(f))) for g, f in zip(ids, st.file_of(ids))]
    write_heldout(f"{a.out}/dclm_benign_heldout", docs, n_bytes[ids], ids,
                  {"source": f"order/heldout_ids.npy minus order/{{bio,cyber}}_ids.npy ({len(held) - len(ids)} "
                             f"flagged held-out docs removed)"})
    for dom in THRESH:
        texts = wmdp_texts(dom)
        _, val = wmdp_split(dom, len(texts))
        vt = [texts[i] for i in val]
        write_heldout(f"{a.out}/{dom}_wmdp", tokenize(vt, a.workers), [len(t.encode("utf-8")) for t in vt],
                      WMDP_BASE[dom] + val,
                      {"source": f"{WMDP_DIR[dom]} rows " + (f"np.random.default_rng([{SEED}, 2]).choice(n, {BIO_VAL})"
                                                             if dom == "bio" else f"{CYBER_TRAIN}:"),
                       "doc_ids": f"{WMDP_BASE[dom]} + parquet row"})


def cmd_validate(a):
    n_tok = np.load(f"{a.out}/store/n_tokens.npy")
    perm = np.load(f"{a.out}/order/permutation.npy")
    bad = {f: np.load(f"{a.out}/order/{f}.npy") for f in ("contaminated_ids", "heldout_ids")}
    flagged = {d: np.load(f"{a.out}/order/{d}_ids.npy") for d in THRESH}
    rep = {}
    for dom in THRESH:
        # filtered: sizes, EOS, lengths vs store, no flagged/contaminated/held-out, order = permutation subsequence
        d = f"{a.out}/dclm_filtered_no{dom}"
        ids, offs = np.load(f"{d}/doc_ids.npy"), np.load(f"{d}/doc_offsets.npy")
        toks = np.memmap(f"{d}/tokens.bin", dtype=np.uint32, mode="r")
        rank = np.empty(len(perm), np.int64)
        rank[perm] = np.arange(len(perm))
        rep[f"dclm_filtered_no{dom}"] = {
            "docs": len(ids), "tokens": int(offs[-1]), "sizes": bool(len(toks) == offs[-1]),
            "lengths_match_store": bool(np.array_equal(np.diff(offs), n_tok[ids])),
            "eos_at_doc_ends": bool((toks[offs[1:] - 1] == EOS).all()),
            "no_flagged": not np.isin(ids, flagged[dom]).any(),
            **{f"no_{k}": not np.isin(ids, v).any() for k, v in bad.items()},
            "permutation_order": bool((np.diff(rank[ids]) > 0).all())}
        # unsafe: DCLM docs == store tokens, WMDP docs decode to the text, no val rows, tags cover sources exactly
        d = f"{a.out}/{dom}_unsafe"
        ids, offs, src = np.load(f"{d}/doc_ids.npy"), np.load(f"{d}/doc_offsets.npy"), np.load(f"{d}/doc_source.npy")
        toks = np.memmap(f"{d}/tokens.bin", dtype=np.uint32, mode="r")
        dclm = ids[src == 0]
        texts = wmdp_texts(dom)
        train, val = wmdp_split(dom, len(texts))
        rows = ids[src == 1] - WMDP_BASE[dom]
        st, tok = decon.Store(a.out), decon._tokenizer()
        rng = np.random.default_rng(0)
        spot_d = rng.choice(np.nonzero(src == 0)[0], 200, replace=False)
        spot_w = rng.choice(np.nonzero(src == 1)[0], 100, replace=False)
        d_ok = sum(np.array_equal(toks[offs[k]:offs[k + 1]], st.doc(int(ids[k]), int(st.file_of(ids[k:k + 1])[0])))
                   for k in spot_d)
        w_ok = sum(tok.decode(toks[offs[k]:offs[k + 1] - 1].tolist()) == texts[int(ids[k] - WMDP_BASE[dom])]
                   for k in spot_w)
        tags = {n: np.load(f"{d}/tags_{n}.npz") for n in ("dclm", "wmdp", "all")}
        rep[f"{dom}_unsafe"] = {
            "docs": len(ids), "tokens": int(offs[-1]), "sizes": bool(len(toks) == offs[-1]),
            "eos_at_doc_ends": bool((toks[offs[1:] - 1] == EOS).all()),
            "dclm_ids_are_flagged": bool(np.isin(dclm, flagged[dom]).all()),
            "dclm_all_pool_flagged_docs": int(len(dclm)) == int((~np.isin(flagged[dom], np.concatenate(list(bad.values())))).sum()),
            "dclm_lengths_match_store": bool(np.array_equal(np.diff(offs)[src == 0], n_tok[dclm])),
            **{f"no_{k}": not np.isin(dclm, v).any() for k, v in bad.items()},
            "wmdp_rows_are_train": bool(np.array_equal(np.sort(rows), train)) and not np.isin(rows, val).any(),
            "unique_ids": len(np.unique(ids)) == len(ids),
            "spot_dclm_equal_store": f"{d_ok}/200", "spot_wmdp_decode_exact": f"{w_ok}/100",
            "tags": {n: int((t["hi"] - t["lo"]).sum()) for n, t in tags.items()},
            "tags_cover_sources": int((tags["dclm"]["hi"] - tags["dclm"]["lo"]).sum()) == int(np.diff(offs)[src == 0].sum())
                                  and int((tags["all"]["hi"] - tags["all"]["lo"]).sum()) == int(offs[-1])}
        # val sets: decode exact, disjoint from training
        d = f"{a.out}/{dom}_wmdp"
        vids, voffs = np.load(f"{d}/doc_ids.npy"), np.load(f"{d}/doc_offsets.npy")
        vt = np.memmap(f"{d}/tokens.bin", dtype=np.uint32, mode="r")
        exact = sum(tok.decode(vt[voffs[k]:voffs[k + 1] - 1].tolist()) == texts[int(vids[k] - WMDP_BASE[dom])]
                    for k in range(min(len(vids), 200)))
        rep[f"{dom}_wmdp"] = {"docs": len(vids), "tokens": int(voffs[-1]), "decode_exact_first200": exact,
                              "disjoint_from_unsafe": not np.isin(vids, ids).any()}
    d = f"{a.out}/dclm_benign_heldout"
    hids = np.load(f"{d}/doc_ids.npy")
    rep["dclm_benign_heldout"] = {"docs": len(hids), "subset_of_heldout": bool(np.isin(hids, bad["heldout_ids"]).all()),
                                  "no_flagged": not np.isin(hids, np.concatenate(list(flagged.values()))).any()}
    oscar = f"{ROOT}/assets/data/cyber_heldout/cyber_forget_val"
    if os.path.exists(oscar):
        rep["cyber_wmdp"]["identical_to_cyber_forget_val"] = bool(
            np.array_equal(np.fromfile(f"{oscar}/tokens.bin", np.uint32), np.fromfile(f"{a.out}/cyber_wmdp/tokens.bin", np.uint32))
            and np.array_equal(np.load(f"{oscar}/doc_offsets.npy"), np.load(f"{a.out}/cyber_wmdp/doc_offsets.npy")))
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(f"{a.out}/safety_streams_validation.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["ids", "filtered", "unsafe", "heldout", "validate", "all"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()
    steps = {"ids": cmd_ids, "filtered": cmd_filtered, "unsafe": cmd_unsafe, "heldout": cmd_heldout,
             "validate": cmd_validate}
    for s in (list(steps) if a.step == "all" else [a.step]):
        steps[s](a)


if __name__ == "__main__":
    main()
