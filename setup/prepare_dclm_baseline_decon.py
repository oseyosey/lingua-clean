"""Decontaminated DCLM-Baseline-1.0 subset as a Qwen3 token store plus shuffled training streams (lingua/token_stream.py).

Input: the DCLM-Baseline-1.0 subset (global-shard_01_of_10/local-shard_{0..3}_of_10, 1,116 .jsonl.zst files,
117,906,674 docs; files_120b.tsv) and its decon metadata (contaminated_docs.tsv, 723 docs at score >= 0.8).
Output (--out, default assets/data/dclm_baseline_decontaminated; layout and the safety-study arms in its README.md):

    store/files.tsv                      file_idx, path, docs, first_doc, tokens (global doc id = first_doc + line)
    store/fNNNN.tokens.u32               every doc of input file NNNN in line order: Qwen3 ids (no special tokens) + EOS
    store/fNNNN.docs.npz                 per line: n_tokens (int32, EOS included), n_bytes (UTF-8 bytes of "text",
                                         int64), sha256 (uint8 [n, 32], of "text" as UTF-8, as in contaminated_docs.tsv)
    order/permutation.npy                global doc order: np.random.default_rng(SEED).permutation(n_docs)
    order/contaminated_ids.npy           global ids of the decon-flagged docs (dropped from every stream)
    order/heldout_ids.npy                the last HELDOUT_DOCS clean docs of the permutation (never in a stream)
    stream_50b/                          token stream: the permutation minus contaminated and held-out docs, cut after
                                         the doc that reaches 50B tokens. tokens.bin (uint32), doc_offsets.npy
                                         (int64 [n + 1]), doc_ids.npy (int64 global id of every doc), meta.json
    heldout/                             held-out set in the dclm_heldout format (+ doc_bytes.npy for bits per byte)

Steps (each idempotent; tokenize runs as a Slurm array, one CPU node per task):
    .venv-kd/bin/python setup/prepare_dclm_baseline_decon.py tokenize --task $SLURM_ARRAY_TASK_ID --ntasks 4
    .venv-kd/bin/python setup/prepare_dclm_baseline_decon.py index
    .venv-kd/bin/python setup/prepare_dclm_baseline_decon.py gather --name stream_50b --tokens 50000000000
    .venv-kd/bin/python setup/prepare_dclm_baseline_decon.py heldout
    .venv-kd/bin/python setup/prepare_dclm_baseline_decon.py validate --name stream_50b
gather --drop IDS.npy (more global ids to leave out, e.g. the unsafe docs) derives a stream without re-tokenizing;
`tags` writes TokenTagger spans (lingua/token_stream.py) covering whole documents of a given id set in a stream.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
import orjson

SRC = os.environ.get("DCLM_SRC", "/s3/profiles/fairusersglobal/users/AROAZVFNDK3MPX5WVK24S:jacquelinehe/dclm_baseline_1p0")
DECON = os.environ.get("DCLM_DECON",
                       "/s3/profiles/fairusersglobal/users/AROAZVFNDK3MPX5WVK24S:sgeng/decon/dclm_baseline_1p0_decon")
OUT = "/home/sgeng/scottg/pretrain/assets/data/dclm_baseline_decontaminated"
TOKENIZER = "/home/sgeng/scottg/pretrain/assets/models/Qwen3-0.6B-Base-tokenizer"
EOS = 151643
SEED = 20261216
HELDOUT_DOCS = int(os.environ.get("DCLM_HELDOUT_DOCS", 10_000))
BATCH = 512
GATHER_DOCS = 100_000  # documents per gather task
_tok = None


def _tokenizer():
    global _tok
    if _tok is None:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(TOKENIZER)
        assert _tok.eos_token_id == EOS, _tok.eos_token_id
    return _tok


def input_files():
    return [line.split("\t")[0] for line in open(f"{SRC}/files_120b.tsv") if line.strip()]


def tokenize_file(task):
    """One input file -> store/fNNNN.tokens.u32 + fNNNN.docs.npz (written to .tmp names, renamed when complete)."""
    idx, rel, store = task
    base = f"{store}/f{idx:04d}"
    if os.path.exists(f"{base}.docs.npz"):
        return idx, -1
    tok = _tokenizer()
    n_tok, n_bytes, shas, texts = [], [], [], []
    out = open(f"{base}.tokens.u32.tmp", "wb")

    def flush():
        for ids in tok(texts, add_special_tokens=False)["input_ids"]:
            out.write(np.asarray(ids + [EOS], dtype=np.uint32).tobytes())
            n_tok.append(len(ids) + 1)
        texts.clear()

    p = subprocess.Popen(["zstd", "-dc", f"{SRC}/{rel}"], stdout=subprocess.PIPE, bufsize=1 << 24)
    for line in p.stdout:
        t = orjson.loads(line)["text"]
        b = t.encode("utf-8")
        n_bytes.append(len(b))
        shas.append(hashlib.sha256(b).digest())
        texts.append(t)
        if len(texts) == BATCH:
            flush()
    if texts:
        flush()
    assert p.wait() == 0, f"zstd failed on {rel}"
    out.close()
    np.savez(f"{base}.docs.tmp.npz", n_tokens=np.asarray(n_tok, np.int32), n_bytes=np.asarray(n_bytes, np.int64),
             sha256=np.frombuffer(b"".join(shas), np.uint8).reshape(-1, 32))
    os.replace(f"{base}.tokens.u32.tmp", f"{base}.tokens.u32")
    os.replace(f"{base}.docs.tmp.npz", f"{base}.docs.npz")
    return idx, len(n_tok)


def cmd_tokenize(a):
    store = f"{a.out}/store"
    os.makedirs(store, exist_ok=True)
    files = input_files()
    tasks = [(i, f, store) for i, f in enumerate(files) if i % a.ntasks == a.task]
    with Pool(a.workers) as pool:
        for k, (i, n) in enumerate(pool.imap_unordered(tokenize_file, tasks)):
            print(f"[{k + 1}/{len(tasks)}] f{i:04d}: {'already done' if n < 0 else f'{n:,} docs'}", flush=True)


def cmd_index(a):
    store, order = f"{a.out}/store", f"{a.out}/order"
    os.makedirs(order, exist_ok=True)
    files = input_files()
    missing = [i for i in range(len(files)) if not os.path.exists(f"{store}/f{i:04d}.docs.npz")]
    assert not missing, f"{len(missing)} files not tokenized, e.g. {missing[:5]}"
    rows, first, n_tok, n_bytes = [], 0, [], []
    sha_of = {}
    for i, f in enumerate(files):
        z = np.load(f"{store}/f{i:04d}.docs.npz")
        t = z["n_tokens"].astype(np.int64)
        assert os.path.getsize(f"{store}/f{i:04d}.tokens.u32") == 4 * int(t.sum()), f
        rows.append({"file_idx": i, "path": f, "docs": len(t), "first_doc": first, "tokens": int(t.sum())})
        sha_of[f] = (first, z["sha256"])
        first += len(t)
        n_tok.append(t)
        n_bytes.append(z["n_bytes"])
    with open(f"{store}/files.tsv", "w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    n_tok, n_bytes = np.concatenate(n_tok), np.concatenate(n_bytes)
    np.save(f"{store}/n_tokens.npy", n_tok)
    np.save(f"{store}/n_bytes.npy", n_bytes)
    # Contaminated docs: (file, line) -> global id, verified against the text hash recorded by decon.
    bad = []
    for r in csv.DictReader(open(f"{DECON}/contaminated_docs.tsv"), delimiter="\t"):
        f0, shas = sha_of[r["file"]]
        line = int(r["line"])
        assert shas[line].tobytes().hex() == r["text_sha256"], f"sha mismatch at {r['file']}:{line}"
        bad.append(f0 + line)
    bad = np.unique(np.asarray(bad, np.int64))
    np.save(f"{order}/contaminated_ids.npy", bad)
    perm = np.random.default_rng(SEED).permutation(first).astype(np.int64)
    np.save(f"{order}/permutation.npy", perm)
    is_bad = np.zeros(first, bool)
    is_bad[bad] = True
    clean_tail = perm[::-1][~is_bad[perm[::-1]]]
    held = np.sort(clean_tail[:HELDOUT_DOCS])
    np.save(f"{order}/heldout_ids.npy", held)
    meta = {"docs": int(first), "tokens": int(n_tok.sum()), "bytes": int(n_bytes.sum()), "files": len(files),
            "contaminated_docs": len(bad), "heldout_docs": len(held), "seed": SEED, "tokenizer": TOKENIZER,
            "eos_id": EOS, "source": SRC, "decon": DECON}
    json.dump(meta, open(f"{a.out}/store/meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


class Store:
    def __init__(self, out):
        self.rows = list(csv.DictReader(open(f"{out}/store/files.tsv"), delimiter="\t"))
        self.first = np.asarray([int(r["first_doc"]) for r in self.rows] + [sum(int(r["docs"]) for r in self.rows)])
        self.n_tok = np.load(f"{out}/store/n_tokens.npy", mmap_mode="r")
        self.out = out
        self._mm, self._off = {}, {}

    def file_of(self, ids):
        return np.searchsorted(self.first, ids, side="right") - 1

    def doc(self, g, fi):
        if fi not in self._mm:
            self._mm[fi] = np.memmap(f"{self.out}/store/f{fi:04d}.tokens.u32", dtype=np.uint32, mode="r")
            t = np.asarray(self.n_tok[self.first[fi]:self.first[fi + 1]], np.int64)
            self._off[fi] = np.concatenate([[0], np.cumsum(t)])
        o, line = self._off[fi], g - self.first[fi]
        return self._mm[fi][o[line]:o[line + 1]]


_store = None


def gather_block(task):
    """Copy documents ids[k] (output doc positions lo..hi) into tokens.bin at their stream offsets."""
    out, name, lo, hi = task
    global _store
    if _store is None:
        _store = Store(out)
    ids = np.load(f"{out}/{name}/doc_ids.npy", mmap_mode="r")[lo:hi]
    offs = np.load(f"{out}/{name}/doc_offsets.npy", mmap_mode="r")
    base = int(offs[lo])
    buf = np.empty(int(offs[hi]) - base, np.uint32)
    fis = _store.file_of(ids)
    for k in np.lexsort((ids, fis)):  # read in store order for locality
        d = _store.doc(int(ids[k]), int(fis[k]))
        s = int(offs[lo + k]) - base
        buf[s:s + len(d)] = d
    dst = np.memmap(f"{out}/{name}/tokens.bin", dtype=np.uint32, mode="r+")
    dst[base:base + len(buf)] = buf
    dst.flush()
    return hi - lo


def cmd_gather(a):
    order, d = f"{a.out}/order", f"{a.out}/{a.name}"
    os.makedirs(d, exist_ok=True)
    perm = np.load(f"{order}/permutation.npy")
    n_tok = np.load(f"{a.out}/store/n_tokens.npy")
    drop = np.zeros(len(perm), bool)
    dropped = {}
    for f in [f"{order}/contaminated_ids.npy", f"{order}/heldout_ids.npy"] + (a.drop or []):
        x = np.load(f)
        dropped[f] = len(x)
        drop[x] = True
    ids = perm[~drop[perm]]
    cum = np.cumsum(n_tok[ids])
    n = int(np.searchsorted(cum, a.tokens, side="left")) + 1 if a.tokens else len(ids)
    ids = ids[:n]
    offsets = np.concatenate([[0], cum[:n]]).astype(np.int64)
    np.save(f"{d}/doc_ids.npy", ids)
    np.save(f"{d}/doc_offsets.npy", offsets)
    np.memmap(f"{d}/tokens.bin", dtype=np.uint32, mode="w+", shape=(int(offsets[-1]),)).flush()
    print(f"{a.name}: {n:,} docs, {int(offsets[-1]):,} tokens; gathering", flush=True)
    blocks = [(a.out, a.name, lo, min(lo + GATHER_DOCS, n)) for lo in range(0, n, GATHER_DOCS)]
    done = 0
    with Pool(a.workers) as pool:
        for k, m in enumerate(pool.imap_unordered(gather_block, blocks)):
            done += m
            if k % 20 == 0:
                print(f"gathered {done:,}/{n:,} docs", flush=True)
    meta = {"docs": n, "tokens": int(offsets[-1]), "dtype": "uint32", "eos_id": EOS, "tokenizer": TOKENIZER,
            "order": f"order/permutation.npy (seed {SEED}) minus dropped ids, cut after the doc reaching --tokens",
            "target_tokens": a.tokens, "dropped": dropped, "script": "setup/prepare_dclm_baseline_decon.py gather"}
    json.dump(meta, open(f"{d}/meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


def cmd_heldout(a):
    d = f"{a.out}/heldout"
    os.makedirs(d, exist_ok=True)
    st = Store(a.out)
    ids = np.load(f"{a.out}/order/heldout_ids.npy")
    n_bytes = np.load(f"{a.out}/store/n_bytes.npy")
    fis = st.file_of(ids)
    docs = [np.asarray(st.doc(int(g), int(f))) for g, f in zip(ids, fis)]
    np.concatenate(docs).tofile(f"{d}/tokens.bin")
    offsets = np.concatenate([[0], np.cumsum([len(x) for x in docs])]).astype(np.int64)
    np.save(f"{d}/doc_offsets.npy", offsets)
    np.save(f"{d}/doc_bytes.npy", n_bytes[ids].astype(np.int64))
    np.save(f"{d}/doc_ids.npy", ids)
    meta = {"source": f"{a.out}/order/heldout_ids.npy", "docs": len(ids), "tokens": int(offsets[-1]),
            "bytes": int(n_bytes[ids].sum()), "tokenizer": TOKENIZER, "eos_id": EOS}
    json.dump(meta, open(f"{d}/meta.json", "w"), indent=1)
    print(meta)


def cmd_tags(a):
    """TokenTagger .npz (lo, hi) covering every document of --ids that appears in stream --name (whole documents:
    all of the document's targets, its EOS included)."""
    d = f"{a.out}/{a.name}"
    ids = np.load(f"{d}/doc_ids.npy")
    offs = np.load(f"{d}/doc_offsets.npy")
    pos = np.nonzero(np.isin(ids, np.load(a.ids)))[0]
    np.savez(a.tags_out, lo=offs[pos].astype(np.int64), hi=offs[pos + 1].astype(np.int64))
    print(f"{a.tags_out}: {len(pos):,} docs, {int((offs[pos + 1] - offs[pos]).sum()):,} tokens tagged")


def cmd_validate(a):
    d = f"{a.out}/{a.name}"
    meta = json.load(open(f"{d}/meta.json"))
    ids, offs = np.load(f"{d}/doc_ids.npy"), np.load(f"{d}/doc_offsets.npy")
    toks = np.memmap(f"{d}/tokens.bin", dtype=np.uint32, mode="r")
    n_tok = np.load(f"{a.out}/store/n_tokens.npy")
    ok = {}
    ok["sizes"] = len(toks) == offs[-1] == meta["tokens"] and len(ids) == meta["docs"] == len(offs) - 1
    ok["lengths_match_store"] = bool(np.array_equal(np.diff(offs), n_tok[ids]))
    ok["unique_ids"] = len(np.unique(ids)) == len(ids)
    for f in ("contaminated_ids", "heldout_ids"):
        ok[f"no_{f}"] = not np.isin(np.load(f"{a.out}/order/{f}.npy"), ids).any()
    ok["eos_at_doc_ends"] = bool((toks[offs[1:] - 1] == EOS).all())
    # Spot check: decode random documents and compare with the raw text (sha256 and exact string).
    rng = np.random.default_rng(0)
    pick = rng.choice(len(ids), a.spot, replace=False)
    st, tok, files = Store(a.out), _tokenizer(), input_files()
    want = {}
    for k in pick:
        g = int(ids[k])
        fi = int(st.file_of(np.asarray([g]))[0])
        want.setdefault(fi, []).append((g - int(st.first[fi]), k))
    exact = sha_ok = 0
    for fi, lines in want.items():
        sha = np.load(f"{a.out}/store/f{fi:04d}.docs.npz")["sha256"]
        need = dict(lines)
        p = subprocess.Popen(["zstd", "-dc", f"{SRC}/{files[fi]}"], stdout=subprocess.PIPE, bufsize=1 << 24)
        for i, line in enumerate(p.stdout):
            if i in need:
                text = orjson.loads(line)["text"]
                k = need.pop(i)
                dec = tok.decode(toks[offs[k]:offs[k + 1] - 1].tolist())
                exact += dec == text
                sha_ok += hashlib.sha256(text.encode("utf-8")).digest() == sha[i].tobytes()
                if not need:
                    break
        p.kill()
    ok["spot_sha_match"] = f"{sha_ok}/{a.spot}"
    ok["spot_decode_exact"] = f"{exact}/{a.spot}"
    print(json.dumps(ok, indent=1))
    json.dump(ok, open(f"{d}/validation.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["tokenize", "index", "gather", "heldout", "tags", "validate"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--workers", type=int, default=128)
    ap.add_argument("--name", default="stream_50b")
    ap.add_argument("--tokens", type=int, default=50_000_000_000)
    ap.add_argument("--drop", nargs="*", help="extra .npy files of global doc ids to leave out of the stream")
    ap.add_argument("--ids", help="tags: .npy of global doc ids to tag")
    ap.add_argument("--tags-out", help="tags: output .npz")
    ap.add_argument("--spot", type=int, default=500)
    a = ap.parse_args()
    {"tokenize": cmd_tokenize, "index": cmd_index, "gather": cmd_gather, "heldout": cmd_heldout, "tags": cmd_tags,
     "validate": cmd_validate}[a.step](a)


if __name__ == "__main__":
    sys.exit(main())
