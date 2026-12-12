"""Raw-text release of the data-constrained multi-sample study (setup/make_multisample_dc_configs.py): the real pool,
the synthetic views exactly as they were tokenized for training, and the evaluation sets, as zstd JSONL.

Layout (--out, default /home/sgeng/scottg/pretrain/release/multisample_dc; see its README.md):
    source/pool025-NNNNN.jsonl.zst      the first pools_w1152["0.25"]["docs"] documents of setup/build_pool_stream.py's
                                        stream, in pool order: {pool_idx, source_subset, source_row, id, text}
    synthetic/<method>/part-NNNNN.jsonl.zst
                                        one line per view, ordered by stream_pos: {source_row, source_subset, view,
                                        round, kind, generator, stream_pos, stream_pos_2c, meta, text}
    eval/dclm_heldout.jsonl.zst         {id, text}
    eval/synthetic_heldout/<arm>.jsonl.zst
                                        the views of ms_<arm>_heldout (same per-view schema; stream_pos = position in the
                                        held-out stream)
    manifest.json                       per-file lines, uncompressed bytes, compressed bytes, sha256
Work files (bucket files, per-file stats, validation reports) go to --work (default
/home/sgeng/scottg/pretrain/release/_build_multisample_dc); the release itself never contains them.

A synthetic method is one export of setup/export_multisample.py (--pool-mult 0.25 --order sample-major): its
meta.json lists the simplescale runs (run k -> "round" k, sample index i + 100 k), its doc_source.npz gives every
stream document's (subset, source_row, sample, kind), i.e. the exact training membership and order. The views are
re-read from the runs' raw results with export_multisample.py's filters (finish_reason "stop", non-empty text, so
"rejected:*" / "filtered_*" / "length" samples are dropped; </think> stripping only if the export used --strip-think),
restricted to the pool's sources, and every kept view must be a document of the export (and vice versa: the counts
must equal meta["docs"]). "view" = rank of the view's sample index among its source's views in the export.
--export-2c: the export the 2x-Chinchilla run used, if not the same (mix, direct_nothink: an export of round 0 only);
stream_pos_2c = position in it (null if the view is not in it); without --export-2c, stream_pos_2c = stream_pos.

Steps (each idempotent; heavy ones as a CPU-only Slurm job: 32 CPUs / 300 GB schedules quickly on DM1 and builds a
method in ~10 minutes; the source step needs --workers <= 16 at 300 GB):
    .venv-kd/bin/python setup/build_release.py source --workers 16
    .venv-kd/bin/python setup/build_release.py eval
    .venv-kd/bin/python setup/build_release.py synthetic --method mix --workers 32   # METHODS gives export / export_2c
    .venv-kd/bin/python setup/build_release.py validate --method mix --workers 32    # read-back checks -> <work>/reports
    .venv-kd/bin/python setup/build_release.py dropstats --method mix --workers 32   # outcome counts of all samples
    .venv-kd/bin/python setup/build_release.py thinkstats --workers 32               # views with <think> / </think>
    .venv-kd/bin/python setup/build_release.py prompts                               # prompts.md from the harness modules
    .venv-kd/bin/python setup/build_release.py manifest                              # manifest.json over all files

Adding a method later (e.g. mix16 once ms_mix16_pool025_qwen3_tokens exists), one command (from lingua-clean/):
    source ~/scottg/pretrain/setup-scripts/safe_env.sh && sbatch --qos=h100_mdf_explore -c 32 --mem=300G -t 4:00:00 \
        -J release_mix16 -o /home/sgeng/scottg/pretrain/release/_build_multisample_dc/logs/%x-%j.out --chdir=$PWD --wrap \
        ".venv-kd/bin/python setup/build_release.py add --method mix16 --workers 32 \
         --export /home/sgeng/scottg/pretrain/assets/data/ms_mix16_pool025_qwen3_tokens"
("add" = synthetic + validate + dropstats + manifest; the runs come from the export's meta.json; pass --export-2c if
the 2x run used a different export; then add the method to README.md and rerun manifest.)
"""

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np
import orjson

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_multisample import sample_major  # noqa: E402

ROOT = "/home/sgeng/scottg/pretrain"
DATA = f"{ROOT}/assets/data"
OUT = f"{ROOT}/release/multisample_dc"
WORK = f"{ROOT}/release/_build_multisample_dc"
POOL_STREAM = f"{DATA}/dclm_f200w_qwen3_tokens"
POOL_MULT = "0.25"
TOKENIZER = f"{ROOT}/assets/models/Qwen3-0.6B-Base-tokenizer"
EOS = 151643
DCLM_HELDOUT = f"{DATA}/dclm_subsets/dclm_heldout/dclm_heldout.val.jsonl"
DCLM_HELDOUT_TOKENS = f"{DATA}/dclm_qwen3_tokens/dclm_heldout"
HELDOUT_ARMS = ["mix", "direct_nothink", "direct_think", "ideas"]  # ms_<arm>_qwen3_tokens/ms_<arm>_heldout
# Release method -> export used by the 3x-Chinchilla run (and the 2x one unless export_2c).
METHODS = {
    "mix": {"export": f"{DATA}/ms_mix_pool025_3c_qwen3_tokens", "export_2c": f"{DATA}/ms_mix_pool025_qwen3_tokens"},
    "direct_nothink": {"export": f"{DATA}/ms_direct_nothink_pool025_3c_qwen3_tokens",
                       "export_2c": f"{DATA}/ms_direct_nothink_pool025_qwen3_tokens"},
    "active_reading_v2": {"export": f"{DATA}/ms_arv2_pool025_qwen3_tokens"},
    "basegen": {"export": f"{DATA}/ms_basegen_pool025_qwen3_tokens"},
    # Generator-size ablation (Qwen3.5-2B / 27B, same prompts as the 9B arms; one export serves 2x and 3x)
    "mix_qwen35_2b": {"export": f"{DATA}/ms_mix_q2b_pool025_qwen3_tokens"},
    "mix_qwen35_27b": {"export": f"{DATA}/ms_mix_q27b_pool025_qwen3_tokens"},
    "direct_nothink_qwen35_2b": {"export": f"{DATA}/ms_direct_nothink_q2b_pool025_qwen3_tokens"},
    "direct_nothink_qwen35_27b": {"export": f"{DATA}/ms_direct_nothink_q27b_pool025_qwen3_tokens"},
    "mix16": {"export": f"{DATA}/ms_mix16_pool025_qwen3_tokens"},
    "mix16plan": {"export": f"{DATA}/ms_mix16plan_pool025_qwen3_tokens"},
}
TARGET_BYTES = 1_000_000_000  # uncompressed bytes per shard
ZSTD_LEVEL = 10
HEADER = struct.Struct("<qI")  # bucket record: stream_pos, line length
SPOT_CHECKS = 200

_tok = None


def _tokenizer():
    global _tok
    if _tok is None:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(TOKENIZER)
    return _tok


def token_ids(texts):
    return [x + [EOS] for x in _tokenizer()(texts, add_special_tokens=False)["input_ids"]] if texts else []


# --- files ---------------------------------------------------------------------------------------------------------

def write_zst(path, lines, work):
    """Write byte lines (no newline) to path via the zstd CLI; record lines / bytes / sha256 in <work>/filestats."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}"
    proc = subprocess.Popen(["zstd", f"-{ZSTD_LEVEL}", "-q", "-f", "-T1", "-o", tmp], stdin=subprocess.PIPE)
    n, nbytes = 0, 0
    for line in lines:
        proc.stdin.write(line)
        proc.stdin.write(b"\n")
        n += 1
        nbytes += len(line) + 1
    proc.stdin.close()
    assert proc.wait() == 0, path
    h = hashlib.sha256()
    with open(tmp, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    os.replace(tmp, path)
    rel = os.path.relpath(path, OUT_DIR)
    stat = {"file": rel, "lines": n, "uncompressed_bytes": nbytes, "bytes": os.path.getsize(path),
            "sha256": h.hexdigest()}
    os.makedirs(f"{work}/filestats", exist_ok=True)
    json.dump(stat, open(f"{work}/filestats/{rel.replace('/', '__')}.json", "w"))
    return stat


def read_zst(path):
    """Lines (bytes, newline stripped) of a .zst file."""
    proc = subprocess.Popen(["zstd", "-dc", "-q", path], stdout=subprocess.PIPE, bufsize=1 << 24)
    for line in proc.stdout:
        yield line[:-1] if line.endswith(b"\n") else line
    assert proc.wait() == 0, path


def boundaries(est_bytes, target=TARGET_BYTES):
    """Split points [0, ..., n] so each range holds about `target` estimated bytes."""
    c = np.cumsum(est_bytes)
    k = max(1, int(round(c[-1] / target)))
    cuts = np.searchsorted(c, c[-1] * np.arange(1, k) / k, side="left")
    return [0] + sorted(set(int(x) for x in cuts if 0 < x < len(c))) + [len(c)]


def pool_info():
    pm = json.load(open(f"{POOL_STREAM}/meta.json"))
    n = pm["pools_w1152"][POOL_MULT]["docs"]
    src = np.load(f"{POOL_STREAM}/doc_source.npz")
    subsets = [pm["subsets"][i] for i in src["subset"][:n].tolist()]
    return pm, n, subsets, src["source_row"][:n].astype(np.int64)


# --- source/ ----------------------------------------------------------------------------------------------------------

def _source_part(task):
    k, lo, hi, refs, rows, subsets, path = task
    texts, ids, files = [], [], {}
    for ref in refs:
        f = files.get(ref["path"]) or files.setdefault(ref["path"], open(ref["path"], "rb"))
        d = orjson.loads(os.pread(f.fileno(), ref["length"], ref["offset"]))
        texts.append(d["text"])
        ids.append(d["id"])
    for f in files.values():
        f.close()
    # Every document's tokens must equal the pool stream's (build_pool_stream.py tokenizes the raw "text").
    toks = np.memmap(f"{POOL_STREAM}/tokens.bin", dtype=np.uint32, mode="r")
    offs = np.load(f"{POOL_STREAM}/doc_offsets.npy", mmap_mode="r")
    bad = 0
    for s in range(0, len(texts), 1000):  # in batches: token lists of a whole part take tens of GB
        for i, ids_ in enumerate(token_ids(texts[s:s + 1000]), s):
            a, b = int(offs[lo + i]), int(offs[lo + i + 1])
            bad += not np.array_equal(np.asarray(ids_, dtype=np.uint32), toks[a:b])
    lines = (orjson.dumps({"pool_idx": lo + i, "source_subset": subsets[i], "source_row": int(rows[i]), "id": ids[i],
                           "text": texts[i]}) for i in range(hi - lo))
    stat = write_zst(path, lines, WORK_DIR)
    return k, lo, hi, bad, stat


def build_source(a):
    pm, n, subsets, rows = pool_info()
    manifest = pm["manifest"]
    refs = []
    with open(manifest, "rb") as f:
        for line in f:
            if len(refs) == n:
                break
            r = orjson.loads(line)
            assert (r["source_subset"], r["source_row"]) == (subsets[len(refs)], int(rows[len(refs)])), len(refs)
            refs.append(r["_ref"])
    assert len(refs) == n
    offs = np.load(f"{POOL_STREAM}/doc_offsets.npy")
    tok_lens = np.diff(offs[:n + 1])
    cuts = boundaries(tok_lens * a.bytes_per_token + 120)
    tasks = [(k, lo, hi, refs[lo:hi], rows[lo:hi], subsets[lo:hi], f"{OUT_DIR}/source/pool025-{k:05d}.jsonl.zst")
             for k, (lo, hi) in enumerate(zip(cuts, cuts[1:]))]
    bad = 0
    with Pool(a.workers) as pool:
        for k, lo, hi, b, stat in pool.imap_unordered(_source_part, tasks):
            bad += b
            print(f"source part {k}: docs {lo:,}-{hi:,}, {stat['uncompressed_bytes'] / 1e9:.2f} GB -> "
                  f"{stat['bytes'] / 1e9:.2f} GB, token mismatches {b}", flush=True)
    report = {"docs": n, "parts": len(tasks), "token_mismatches": bad, "pool": pm["pools_w1152"][POOL_MULT],
              "last_doc_tokens": int(tok_lens[-1]), "last_doc_tokens_in_pool": int(pm["pools_w1152"][POOL_MULT]["tokens"] - offs[n - 1])}
    json.dump(report, open(f"{WORK_DIR}/source_report.json", "w"), indent=1)
    print(json.dumps(report, indent=1))
    assert bad == 0


# --- synthetic: shared helpers ----------------------------------------------------------------------------------------

def view_meta(result, sample, i):
    """Method-specific meta of sample i: the planned prompt (active_reading_v2), slots / planner (prompt_pool)."""
    if "prompts" in result:  # active_reading_v2: prompts[i] was executed to give samples[i]
        p = result["prompts"][i]
        return {"title": p["title"], "prompt": p["prompt"]}
    meta = {}
    if "slots" in sample:  # prompt_pool (mix16 / mix16plan)
        meta["slots"] = sample["slots"]
        if "round" in sample:
            meta["pool_round"] = sample["round"]
        if result.get("planner") is not None:
            meta["planner_scores"] = result["planner"].get("scores")
            meta["planner_status"] = result["planner"].get("status")
    return meta


def usable(sample, strip_think):
    """export_multisample.read_shard's filter: the sample's text if it would be exported, else None."""
    text = sample["text"]
    if strip_think and sample["finish_reason"] == "stop" and "</think>" in text:
        text = text.rsplit("</think>", 1)[1].strip()
    if sample["finish_reason"] != "stop" or not text:
        return None
    return text


_GEN_RE = re.compile(r"server_args=\{'model_path': '([^']+)'")


def generator_of(run):
    """Model the run's SGLang workers served (from the first worker log's server_args; only that field is read)."""
    for log in sorted(glob.glob(f"{run}/logs/worker*.out"), key=os.path.getsize, reverse=True)[:50]:
        with open(log, "rb") as f:
            m = _GEN_RE.search(f.read(1 << 20).decode("utf-8", "replace"))
        if m:
            return os.path.basename(m.group(1).rstrip("/"))
    raise SystemExit(f"no server_args model_path in {run}/logs")


def make_keys(subset_idx, rows, samples):
    return (np.asarray(subset_idx, np.int64) << 44) | (np.asarray(rows, np.int64) << 10) | np.asarray(samples, np.int64)


class KeyIndex:
    """(subset, source_row, sample) -> stream position of an export."""

    def __init__(self, export):
        self.meta = json.load(open(f"{export}/meta.json"))
        s = np.load(f"{export}/doc_source.npz")
        self.subset, self.row, self.sample, self.kind = (s["subset"].astype(np.int64), s["source_row"].astype(np.int64),
                                                         s["sample"].astype(np.int64), s["kind"].astype(np.int64))
        assert len(self.row) == self.meta["docs"]
        keys = make_keys(self.subset, self.row, self.sample)
        self.order = np.argsort(keys, kind="stable")
        self.sorted = keys[self.order]
        assert (np.diff(self.sorted) > 0).all(), f"{export}: duplicate (source, sample)"

    def lookup(self, keys):
        """Stream positions (-1 = not in the export)."""
        i = np.minimum(np.searchsorted(self.sorted, keys), len(self.sorted) - 1)
        return np.where(self.sorted[i] == keys, self.order[i], -1)

    def views(self):
        """view[stream position] = rank of its sample among its source's samples."""
        src = (self.subset << 34) | self.row
        o = np.lexsort((self.sample, src))
        s = src[o]
        starts = np.searchsorted(s, s, side="left")
        view = np.empty(len(o), np.int64)
        view[o] = np.arange(len(o)) - starts
        return view


def export_runs(meta):
    return meta["run"] if isinstance(meta["run"], list) else [meta["run"]]


# --- synthetic/<method>/ --------------------------------------------------------------------------------------------

G = {}  # set in the parent before the worker pool forks


def _scan(task):
    """Phase 1: read shards, keep exported views, append records to per-part bucket files."""
    t, shards = task
    idx, idx2, pool_keys, cuts = G["idx"], G["idx2"], G["pool_keys"], G["cuts"]
    subset_ids, view, gens, strip = G["subset_ids"], G["view"], G["gens"], G["strip_think"]
    outs, n_kept, n_missing, n_nonpool = {}, 0, 0, 0
    for run_idx, uri in shards:
        for line in open(uri, "rb"):
            r = orjson.loads(line)["result"]
            src = r["source"]
            subset, row = src["source_subset"], int(src["source_row"])
            si = subset_ids.get(subset, -1)
            pk = (si << 34) | row
            j = np.searchsorted(pool_keys, pk)
            if si < 0 or j >= len(pool_keys) or pool_keys[j] != pk:
                n_nonpool += 1
                continue
            if "prompts" in r:
                assert len(r["prompts"]) == len(r["samples"]), (uri, row)
            kept = [(i, s, txt) for i, s in enumerate(r["samples"]) if (txt := usable(s, strip)) is not None]
            if not kept:
                continue
            keys = make_keys([si] * len(kept), [row] * len(kept), [i + 100 * run_idx for i, _, _ in kept])
            pos = idx.lookup(keys)
            pos2 = idx2.lookup(keys) if idx2 is not None else pos
            for (i, s, txt), p, p2 in zip(kept, pos.tolist(), pos2.tolist()):
                if p < 0:
                    n_missing += 1
                    continue
                rec = {"source_row": row, "source_subset": subset, "view": int(view[p]), "round": run_idx,
                       "kind": s["kind"], "generator": gens[run_idx], "stream_pos": p,
                       "stream_pos_2c": p2 if p2 >= 0 else None, "meta": view_meta(r, s, i), "text": txt}
                b = orjson.dumps(rec)
                part = int(np.searchsorted(cuts, p, side="right")) - 1
                f = outs.get(part)
                if f is None:
                    os.makedirs(f"{G['tmp']}/p{part:05d}", exist_ok=True)
                    f = outs[part] = open(f"{G['tmp']}/p{part:05d}/t{t:05d}.bin", "wb", buffering=1 << 20)
                f.write(HEADER.pack(p, len(b)))
                f.write(b)
                n_kept += 1
    for f in outs.values():
        f.close()
    return t, n_kept, n_missing, n_nonpool


def _gather(part):
    """Phase 2: one part's records, sorted by stream position (must be exactly cuts[part]..cuts[part + 1] - 1)."""
    lo, hi = G["cuts"][part], G["cuts"][part + 1]
    recs = []
    for path in sorted(glob.glob(f"{G['tmp']}/p{part:05d}/t*.bin")):
        buf = open(path, "rb").read()
        o = 0
        while o < len(buf):
            p, n = HEADER.unpack_from(buf, o)
            o += HEADER.size
            recs.append((p, buf[o:o + n]))
            o += n
    recs.sort(key=lambda x: x[0])
    assert [p for p, _ in recs] == list(range(lo, hi)), f"part {part}: positions are not exactly {lo}..{hi - 1}"
    stat = write_zst(f"{G['out']}/part-{part:05d}.jsonl.zst", (b for _, b in recs), WORK_DIR)
    shutil.rmtree(f"{G['tmp']}/p{part:05d}")
    return part, stat


def build_synthetic(a):
    spec = METHODS.get(a.method, {})
    export = a.export or spec.get("export")
    export_2c = a.export_2c or spec.get("export_2c")
    assert export and os.path.exists(f"{export}/meta.json"), f"no export for {a.method}"
    idx = KeyIndex(export)
    meta = idx.meta
    runs = export_runs(meta)
    if a.runs:
        assert [os.path.normpath(r) for r in a.runs] == [os.path.normpath(r) for r in runs], (a.runs, runs)
    assert meta.get("pool") and str(meta["pool"]["mult"]) == POOL_MULT and meta["pool"]["stream"] == POOL_STREAM, meta.get("pool")
    strip = "think_stripped" in meta["dropped_samples"]
    idx2 = KeyIndex(export_2c) if export_2c else None
    if idx2 is not None:
        assert set(export_runs(idx2.meta)) <= set(runs) and export_runs(idx2.meta)[0] == runs[0]
        assert ("think_stripped" in idx2.meta["dropped_samples"]) == strip
    pm, n_pool, pool_subsets, pool_rows = pool_info()
    subset_ids = {s: i for i, s in enumerate(meta["subsets"])}
    assert set(pool_subsets) <= set(subset_ids)
    pool_keys = np.sort((np.asarray([subset_ids[s] for s in pool_subsets], np.int64) << 34) | pool_rows)
    gens = [generator_of(r) for r in runs]
    print(f"{a.method}: export {export} ({meta['docs']:,} docs), 2c {export_2c}, runs {runs}, generators {gens}, "
          f"strip_think {strip}", flush=True)

    # Shards: only the chunks holding pool sources (manifests share the pool's order), as the export read them.
    shards = []
    for k, run in enumerate(runs):
        ds = json.load(open(f"{run}/results/dataset.json"))
        shards += [(k, s["uri"]) for s in sorted(ds["shards"], key=lambda s: s["chunk"]) if s["chunk"] * ds["chunk_size"] < n_pool]

    # Parts of ~TARGET_BYTES by stream position: line bytes estimated from the token counts (ratio from a few shards).
    offs = np.load(f"{export}/doc_offsets.npy")
    tok_lens = np.diff(offs)
    sample_bytes, sample_toks = 0, 0
    for k_run, uri in shards[:2] + shards[-2:]:
        for line in open(uri, "rb"):
            r = orjson.loads(line)["result"]
            src = r["source"]
            si = subset_ids[src["source_subset"]]
            for i, s in enumerate(r["samples"]):
                txt = usable(s, strip)
                if txt is None:
                    continue
                p = idx.lookup(make_keys([si], [int(src["source_row"])], [i + 100 * k_run]))[0]
                if p >= 0:
                    sample_bytes += len(orjson.dumps({"meta": view_meta(r, s, i), "text": txt})) + 200
                    sample_toks += int(tok_lens[p])
    ratio = sample_bytes / max(1, sample_toks)
    cuts = boundaries(tok_lens * ratio)
    out = f"{OUT_DIR}/synthetic/{a.method}"
    tmp = f"{WORK_DIR}/tmp_{a.method}"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(f"{out}/part-*.jsonl.zst"):
        os.remove(f)  # a rebuild may cut the parts differently
    for f in glob.glob(f"{WORK_DIR}/filestats/synthetic__{a.method}__part-*.json"):
        os.remove(f)
    print(f"{len(shards):,} shards, {len(cuts) - 1} parts ({ratio:.2f} est. line bytes per token)", flush=True)
    G.update(idx=idx, idx2=idx2, pool_keys=pool_keys, cuts=cuts, subset_ids=subset_ids, view=idx.views(), gens=gens,
             strip_think=strip, tmp=tmp, out=out)
    n_tasks = a.workers * 3
    tasks = [(t, shards[t::n_tasks]) for t in range(n_tasks)]
    kept = missing = nonpool = 0
    t0 = time.time()
    with Pool(a.workers) as pool:
        for t, k, m, npl in pool.imap_unordered(_scan, tasks):
            kept, missing, nonpool = kept + k, missing + m, nonpool + npl
        print(f"scan: {kept:,} views kept, {missing} not in the export, {nonpool:,} non-pool source rows skipped "
              f"({time.time() - t0:.0f}s)", flush=True)
        assert missing == 0 and kept == meta["docs"], (kept, missing, meta["docs"])
        stats = []
        for part, stat in pool.imap_unordered(_gather, range(len(cuts) - 1)):
            stats.append(stat)
            print(f"part {part}: {stat['lines']:,} lines, {stat['uncompressed_bytes'] / 1e9:.2f} GB -> "
                  f"{stat['bytes'] / 1e9:.2f} GB", flush=True)
    shutil.rmtree(tmp)
    info = {"method": a.method, "export": export, "export_2c": export_2c, "runs": runs, "generators": gens,
            "strip_think": strip, "docs": meta["docs"], "parts": [[lo, hi] for lo, hi in zip(cuts, cuts[1:])],
            "views": kept, "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(info, open(f"{WORK_DIR}/synthetic_{a.method}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "parts"}, indent=1))


# --- dropstats: why samples were not exported ----------------------------------------------------------------------

def _drops(task):
    shards, pool_keys, subset_ids, strip = task
    c = {}
    for run_idx, uri in shards:
        for line in open(uri, "rb"):
            r = orjson.loads(line)["result"]
            pk = (subset_ids.get(r["source"]["source_subset"], -1) << 34) | int(r["source"]["source_row"])
            j = np.searchsorted(pool_keys, pk)
            if j >= len(pool_keys) or pool_keys[j] != pk:
                continue
            for s in r["samples"]:
                fr = s["finish_reason"] or "none"
                why = "kept" if usable(s, strip) is not None else ("empty" if fr == "stop" else fr)
                k = f"round{run_idx}:{why}"
                c[k] = c.get(k, 0) + 1
    return c


def dropstats(a):
    """Counts of generated samples of pool sources by outcome (kept / finish_reason of the dropped ones), per round."""
    info = json.load(open(f"{WORK_DIR}/synthetic_{a.method}.json"))
    meta = json.load(open(f"{info['export']}/meta.json"))
    _, n_pool, pool_subsets, pool_rows = pool_info()
    subset_ids = {s: i for i, s in enumerate(meta["subsets"])}
    pool_keys = np.sort((np.asarray([subset_ids[s] for s in pool_subsets], np.int64) << 34) | pool_rows)
    shards = []
    for k, run in enumerate(info["runs"]):
        ds = json.load(open(f"{run}/results/dataset.json"))
        shards += [(k, s["uri"]) for s in ds["shards"] if s["chunk"] * ds["chunk_size"] < n_pool]
    n = a.workers * 3
    total = {}
    with Pool(a.workers) as pool:
        for c in pool.imap_unordered(_drops, [(shards[t::n], pool_keys, subset_ids, info["strip_think"]) for t in range(n)]):
            for k, v in c.items():
                total[k] = total.get(k, 0) + v
    total = dict(sorted(total.items(), key=lambda kv: (kv[0].split(":")[0], -kv[1])))
    assert sum(v for k, v in total.items() if k.endswith(":kept")) == meta["docs"]
    os.makedirs(f"{WORK_DIR}/reports", exist_ok=True)
    json.dump(total, open(f"{WORK_DIR}/reports/dropped_{a.method}.json", "w"), indent=1)
    print(a.method, json.dumps(total, indent=1))


# --- thinkstats: views containing reasoning tags ---------------------------------------------------------------------

def _think_file(path):
    n = op = cl = either = 0
    for line in read_zst(path):
        n += 1
        a, b = b"<think>" in line, b"</think>" in line
        if a or b:  # check on the decoded text (tags inside other fields would not count)
            t = orjson.loads(line).get("text", "")
            a, b = "<think>" in t, "</think>" in t
        op, cl, either = op + a, cl + b, either + (a or b)
    return path, n, op, cl, either


def thinkstats(a):
    """Per folder of zst files under synthetic/ and eval/: views whose text contains "<think>" / "</think>"."""
    files = sorted(glob.glob(f"{OUT_DIR}/synthetic/*/part-*.jsonl.zst")) + \
        sorted(glob.glob(f"{OUT_DIR}/eval/synthetic_heldout/*.jsonl.zst"))
    out = {}
    with Pool(a.workers) as pool:
        for path, n, op, cl, either in pool.imap_unordered(_think_file, files):
            rel = os.path.relpath(path, OUT_DIR)
            key = os.path.dirname(rel) if rel.startswith("synthetic/") else rel.replace(".jsonl.zst", "")
            d = out.setdefault(key, {"views": 0, "open_think": 0, "close_think": 0, "either": 0})
            for k, v in (("views", n), ("open_think", op), ("close_think", cl), ("either", either)):
                d[k] += v
    for d in out.values():
        d["either_pct"] = 100 * d["either"] / max(1, d["views"])
    out = dict(sorted(out.items()))
    os.makedirs(f"{WORK_DIR}/reports", exist_ok=True)
    json.dump(out, open(f"{WORK_DIR}/reports/think_tags.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


# --- validate ----------------------------------------------------------------------------------------------------------

def _check_part(task):
    part, path, lo, hi, checks, checks2 = task
    pool_keys, subset_ids = G["pool_keys"], G["subset_ids"]
    n, rows, nonpool, kinds, rounds, n2c, text_bytes = 0, [], 0, {}, {}, 0, 0
    sampled, sampled2 = {}, {}
    expect = lo
    for line in read_zst(path):
        d = orjson.loads(line)
        assert d["stream_pos"] == expect, (path, d["stream_pos"], expect)
        expect += 1
        n += 1
        pk = (subset_ids[d["source_subset"]] << 34) | d["source_row"]
        j = np.searchsorted(pool_keys, pk)
        nonpool += not (j < len(pool_keys) and pool_keys[j] == pk)
        rows.append(pk)
        kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
        rounds[d["round"]] = rounds.get(d["round"], 0) + 1
        text_bytes += len(d["text"].encode())
        if d["stream_pos_2c"] is not None:
            n2c += 1
            if d["stream_pos_2c"] in checks2:
                sampled2[d["stream_pos_2c"]] = d["text"]
        if d["stream_pos"] in checks:
            sampled[d["stream_pos"]] = d["text"]
    assert expect == hi, (path, expect, hi)

    def compare(texts, export):
        toks = np.memmap(f"{export}/tokens.bin", dtype=np.uint32, mode="r")
        offs = np.load(f"{export}/doc_offsets.npy", mmap_mode="r")
        ps = sorted(texts)
        bad = [p for p, ids in zip(ps, token_ids([texts[p] for p in ps]))
               if not np.array_equal(np.asarray(ids, np.uint32), toks[int(offs[p]):int(offs[p + 1])])]
        return len(ps), bad

    c1, bad1 = compare(sampled, G["export"])
    c2, bad2 = compare(sampled2, G["export_2c"]) if G["export_2c"] else (0, [])
    return {"part": part, "lines": n, "nonpool": nonpool, "kinds": kinds, "rounds": rounds, "n2c": n2c,
            "text_bytes": text_bytes, "src_keys": np.unique(np.asarray(rows, np.int64)), "checked": c1,
            "bad": bad1, "checked_2c": c2, "bad_2c": bad2}


def consumed(export):
    """Documents of an export read (fully or partly) by the 2x / 3x runs: the synthetic stream is read in "unique" mode
    from its start, 2,098,176 / 4,196,352 sequences of 4,096 tokens (+1 overlap token) at 2x / 3x Chinchilla."""
    offs = np.load(f"{export}/doc_offsets.npy")
    out = {}
    for name, seqs in (("2x", 8196 * 256), ("3x", 16392 * 256)):
        end = seqs * 4096 + 1
        out[name] = {"tokens": end, "docs_touched": int(np.searchsorted(offs, end, side="left"))} if end <= offs[-1] else None
    return out


def verify_order(idx, seed=0):
    """Recompute export_multisample.sample_major from the release's own fields: the export's input order is the views
    sorted by (round, pool order = source_row, sample index); stream position = perm order. True if it reproduces."""
    o = np.lexsort((idx.sample, idx.row, idx.sample // 100))
    keys = list(zip(idx.subset[o].tolist(), idx.row[o].tolist()))
    perm = sample_major(keys, seed)  # perm[stream index] = index in the export's input order
    return bool(np.array_equal(o[perm], np.arange(len(o))))


def validate(a):
    info = json.load(open(f"{WORK_DIR}/synthetic_{a.method}.json"))
    idx = KeyIndex(info["export"])
    meta = idx.meta
    pm, n_pool, pool_subsets, pool_rows = pool_info()
    subset_ids = {s: i for i, s in enumerate(meta["subsets"])}
    pool_keys = np.sort((np.asarray([subset_ids[s] for s in pool_subsets], np.int64) << 34) | pool_rows)
    rng = np.random.default_rng(12345)
    checks = set(rng.choice(meta["docs"], SPOT_CHECKS, replace=False).tolist()) | {0, meta["docs"] - 1}
    meta2 = json.load(open(f"{info['export_2c']}/meta.json")) if info["export_2c"] else None
    checks2 = set(rng.choice(meta2["docs"], SPOT_CHECKS // 2, replace=False).tolist()) if meta2 else set()
    G.update(pool_keys=pool_keys, subset_ids=subset_ids, export=info["export"], export_2c=info["export_2c"])
    out = f"{OUT_DIR}/synthetic/{a.method}"
    tasks = [(k, f"{out}/part-{k:05d}.jsonl.zst", lo, hi, {p for p in checks if lo <= p < hi}, checks2)
             for k, (lo, hi) in enumerate(info["parts"])]
    assert sorted(glob.glob(f"{out}/part-*.jsonl.zst")) == [t[1] for t in tasks]
    with Pool(a.workers) as pool:
        res = sorted(pool.imap_unordered(_check_part, tasks), key=lambda r: r["part"])
    src = np.unique(np.concatenate([r["src_keys"] for r in res]))
    kinds, rounds = {}, {}
    for r in res:
        for k, v in r["kinds"].items():
            kinds[k] = kinds.get(k, 0) + v
        for k, v in r["rounds"].items():
            rounds[str(k)] = rounds.get(str(k), 0) + v
    views_per_src = np.bincount(np.searchsorted(src, (idx.subset << 34) | idx.row))
    report = {
        "method": a.method, "export": info["export"], "export_2c": info["export_2c"], "runs": info["runs"],
        "generators": info["generators"], "strip_think": info["strip_think"],
        "lines": sum(r["lines"] for r in res), "export_docs": meta["docs"],
        "lines_match_export": sum(r["lines"] for r in res) == meta["docs"],
        "stream_pos_cover": "0..docs-1 exactly once, in order (checked per part)",
        "sources": int(len(src)), "export_sources": meta["sources"], "nonpool_views": sum(r["nonpool"] for r in res),
        "sources_not_in_pool": int(len(np.setdiff1d(src, pool_keys))),
        "kinds": kinds, "export_kind_docs": meta["kind_docs"], "kinds_match_export": kinds == meta["kind_docs"],
        "rounds": rounds, "views_per_source": {"min": int(views_per_src.min()), "mean": float(views_per_src.mean()),
                                               "max": int(views_per_src.max())},
        "text_bytes": sum(r["text_bytes"] for r in res), "tokens": meta["tokens"],
        "token_checks": sum(r["checked"] for r in res), "token_mismatches": [p for r in res for p in r["bad"]],
        "consumed": consumed(info["export"]),
        "order_reproduces_sample_major_seed0": verify_order(idx),
    }
    if meta2:
        report.update(views_with_stream_pos_2c=sum(r["n2c"] for r in res),
                      export_2c_docs=meta2["docs"], token_checks_2c=sum(r["checked_2c"] for r in res),
                      token_mismatches_2c=sorted({p for r in res for p in r["bad_2c"]}),
                      consumed_2c=consumed(info["export_2c"]),
                      order_2c_reproduces_sample_major_seed0=verify_order(KeyIndex(info["export_2c"])))
        report["stream_pos_2c_match_export"] = report["views_with_stream_pos_2c"] == meta2["docs"]
    os.makedirs(f"{WORK_DIR}/reports", exist_ok=True)
    json.dump(report, open(f"{WORK_DIR}/reports/synthetic_{a.method}.json", "w"), indent=1)
    print(json.dumps(report, indent=1))
    ok = (report["lines_match_export"] and report["nonpool_views"] == 0 and not report["token_mismatches"]
          and report["sources"] == meta["sources"] and report["kinds_match_export"]
          and (not meta2 or (report["stream_pos_2c_match_export"] and not report["token_mismatches_2c"])))
    assert ok, "validation failed"


# --- eval/ -------------------------------------------------------------------------------------------------------------

def build_eval(a):
    report = {}
    # DCLM heldout: the 10k documents as tokenized for the dclm_heldout stream (raw "text").
    docs = [orjson.loads(line) for line in open(DCLM_HELDOUT, "rb")]
    toks = np.fromfile(f"{DCLM_HELDOUT_TOKENS}/tokens.bin", dtype=np.uint32)
    offs = np.load(f"{DCLM_HELDOUT_TOKENS}/doc_offsets.npy")
    bad = sum(not np.array_equal(np.asarray(ids, np.uint32), toks[offs[i]:offs[i + 1]])
              for i, ids in enumerate(token_ids([d["text"] for d in docs])))
    assert len(docs) == len(offs) - 1 and bad == 0, (len(docs), bad)
    write_zst(f"{OUT_DIR}/eval/dclm_heldout.jsonl.zst",
              (orjson.dumps({"id": d["id"], "text": d["text"]}) for d in docs), WORK_DIR)
    report["dclm_heldout"] = {"docs": len(docs), "token_mismatches": bad, "source": DCLM_HELDOUT}
    _, _, pool_subsets, pool_rows = pool_info()
    pool_set = set(zip(pool_subsets, pool_rows.tolist()))

    # Synthetic heldouts: the last --heldout-sources sources of each full f200w run (export_multisample.py).
    for arm in HELDOUT_ARMS:
        export = f"{DATA}/ms_{arm}_qwen3_tokens"
        hdir = f"{export}/ms_{arm}_heldout"
        meta, hmeta = json.load(open(f"{export}/meta.json")), json.load(open(f"{hdir}/meta.json"))
        run = export_runs(meta)
        assert len(run) == 1
        run = run[0]
        strip = "think_stripped" in meta["dropped_samples"]
        s = np.load(f"{hdir}/doc_source.npz")
        subsets = hmeta["subsets"]
        hkeys = {(subsets[a_], int(r), int(m)): p for p, (a_, r, m) in
                 enumerate(zip(s["subset"].tolist(), s["source_row"].tolist(), s["sample"].tolist()))}
        hsrc = {(k[0], k[1]) for k in hkeys}
        gen = generator_of(run)
        ds = json.load(open(f"{run}/results/dataset.json"))
        recs, found = {}, set()
        for sh in sorted(ds["shards"], key=lambda x: x["chunk"], reverse=True):
            for line in open(sh["uri"], "rb"):
                r = orjson.loads(line)["result"]
                key = (r["source"]["source_subset"], int(r["source"]["source_row"]))
                if key not in hsrc:
                    continue
                found.add(key)
                for i, smp in enumerate(r["samples"]):
                    txt = usable(smp, strip)
                    if txt is None:
                        continue
                    p = hkeys.get((key[0], key[1], i))
                    assert p is not None, (arm, key, i)
                    recs[p] = {"source_row": key[1], "source_subset": key[0], "sample": i, "round": 0,
                               "kind": smp["kind"], "generator": gen, "stream_pos": p, "stream_pos_2c": None,
                               "meta": view_meta(r, smp, i), "text": txt}
            if len(found) == len(hsrc):
                break
        assert sorted(recs) == list(range(hmeta["docs"])), (arm, len(recs), hmeta["docs"])
        by_src = {}
        for p in sorted(recs):
            by_src.setdefault((recs[p]["source_subset"], recs[p]["source_row"]), []).append(recs[p]["sample"])
        for p, d in recs.items():
            d["view"] = sorted(by_src[(d["source_subset"], d["source_row"])]).index(d.pop("sample"))
        htoks = np.fromfile(f"{hdir}/tokens.bin", dtype=np.uint32)
        hoffs = np.load(f"{hdir}/doc_offsets.npy")
        ps = sorted(recs)
        bad = sum(not np.array_equal(np.asarray(ids, np.uint32), htoks[hoffs[p]:hoffs[p + 1]])
                  for p, ids in zip(ps, token_ids([recs[p]["text"] for p in ps])))
        assert bad == 0, (arm, bad)
        order = ["source_row", "source_subset", "view", "round", "kind", "generator", "stream_pos", "stream_pos_2c",
                 "meta", "text"]
        write_zst(f"{OUT_DIR}/eval/synthetic_heldout/{arm}.jsonl.zst",
                  (orjson.dumps({k: recs[p][k] for k in order}) for p in ps), WORK_DIR)
        report[f"synthetic_heldout/{arm}"] = {
            "views": len(recs), "heldout_docs": hmeta["docs"], "sources": len(hsrc), "heldout_sources": hmeta["sources"],
            "token_mismatches": bad, "run": run, "generator": gen, "export": hdir,
            "source_rows": [min(k[1] for k in hsrc), max(k[1] for k in hsrc)],
            "sources_in_pool": len(hsrc & pool_set)}
        print(arm, report[f"synthetic_heldout/{arm}"], flush=True)
    os.makedirs(f"{WORK_DIR}/reports", exist_ok=True)
    json.dump(report, open(f"{WORK_DIR}/reports/eval.json", "w"), indent=1)


# --- prompts.md ---------------------------------------------------------------------------------------------------------

SIMPLESCALE_SRC = f"{ROOT}/simplescale/src"  # branch multisample-dc-study, commit eef8df7


def build_prompts(a):
    """prompts.md: the prompt texts verbatim from the simplescale harness modules (not retyped)."""
    sys.path.insert(0, SIMPLESCALE_SRC)
    from simplescale.harnesses import arv2, megadocs, multisample as ms

    def block(text):
        return "````text\n" + text + "\n````\n"

    md = ["# Prompts of the synthetic datasets\n",
          "Verbatim from `simplescale/src/simplescale/harnesses/{multisample,megadocs,arv2}.py` (github.com/scottgeng00/"
          "simplescale, branch `multisample-dc-study`, commit `eef8df7`); generated by `lingua-clean/setup/build_release.py"
          " prompts`. `{text}` = the source document (cut to its first 4,096 Qwen3.5 tokens if longer).\n",
          "## Sampling (all instruct-model calls)\n",
          f"`multisample.DEFAULT_PARAMS` = `{json.dumps(ms.DEFAULT_PARAMS)}`; the manifests set `max_new_tokens` 4096 for "
          "thinking-off calls and 16384 for thinking-on planning calls (`strategy_max_new_tokens`). Thinking is the Qwen3.5 "
          "chat-template switch `enable_thinking`; with thinking on, everything up to `</think>` is cut and only the answer "
          "is kept.\n",
          "## wiki (direct_nothink; also the 8th prompt of mix)\n",
          "Two messages: a system message and a user message (WRAP's Wikipedia-style rephrase, full-document version from "
          "Megadocs, arXiv:2603.18534). direct_nothink: `n` samples from one request (8 in round 0, 6 in the "
          "top-up round), thinking off; the direct_think held-out set used the same prompt with thinking on "
          "(max_new_tokens 16384).\n",
          "System:\n", block(megadocs.SYSTEM), "User:\n", block(megadocs.REPHRASE),
          "## mix: 7 FinePhrase format prompts + wiki\n",
          "One call per prompt, thinking off, one user message `<prompt>\\nDocument:\\n<text>` (no system message); the "
          "8th view is the wiki prompt above. Prompts verbatim from HuggingFaceFW/finephrase (commentary and explanation "
          "left out).\n"]
    for kind, prompt in ms.FINEPHRASE.items():
        md += [f"### {kind}\n", block(prompt + "\nDocument:\n{text}")]
    md += ["## basegen (Qwen3.5-9B-Base, raw completion)\n",
           "No chat template. Prompt (`multisample.BASE_PROMPT`; the source is cut back to a paragraph / sentence boundary "
           "if it was truncated):\n", block(ms.BASE_PROMPT),
           f"Sampling `multisample.BASE_PARAMS` = `{json.dumps(ms.BASE_PARAMS)}` (manifest: max_new_tokens 8192), "
           f"8 independent requests per source, stop strings `{json.dumps(ms.BASE_STOP)}`, stop token ids "
           f"`{ms.BASE_STOP_TOKEN_IDS}` (Qwen3.5 `<|im_start|>`, `<|im_end|>`). Post-processing: see README.\n",
           "## active_reading_v2 (plan, then execute)\n",
           "### Stage 1: plan prompt (`arv2.PLAN`, thinking on)\n",
           "`{n}` = prompts asked in this call, `{previous}` = empty for the first call, else `arv2.PREVIOUS` filled with the "
           "earlier calls' prompts (title + first 30 words), `{slots}` = one assignment line per prompt (see below), "
           "`{examples}` = one of the 6 fictional worked examples (`arv2.EXAMPLES`, drawn at random), `{text}` = source.\n",
           block(arv2.PLAN), "### `arv2.PREVIOUS`\n", block(arv2.PREVIOUS),
           "### Assignment slots (`arv2.slots`)\n",
           "Per prompt: `- Prompt {i}: {length}; {quality}; form: {form} (alternative: {alt}).` Length drawn from "
           "`LENGTHS` (label, weight, nominal words), restricted to nominal words <= 1.2 x source words; quality from "
           f"`QUALITY` (rough only if nominal words <= {arv2.ROUGH_MAX_WORDS}); form + a different alternative from `FORMS` "
           "(name, weight, allowed for rough), rough pages only from rough-compatible forms.\n",
           block("LENGTHS = " + json.dumps(arv2.LENGTHS) + "\nQUALITY = " + json.dumps(arv2.QUALITY) + "\nFORMS = "
                 + json.dumps(arv2.FORMS)),
           "### Stage 2: execute prompt (`arv2.EXEC`, thinking off)\n",
           "`{prompt}` = one planned prompt after `arv2.sanitize_prompt` (references to \"the text\" / \"the source\" "
           "rewritten), `{text}` = source. The planned title and prompt of every view are in its `meta`.\n",
           block(arv2.EXEC), "### Fictional worked examples (`arv2.EXAMPLES`)\n"]
    for i, ex in enumerate(arv2.EXAMPLES):
        md += [f"#### Example {i + 1}\n", block(ex)]
    md += ["## ideas (Active Reading v1; only in eval/synthetic_heldout/ideas)\n",
           "Stage 1 (thinking on, `n` = 8, `examples` = `multisample.STRATEGY_EXAMPLES`):\n", block(ms.STRATEGIES),
           "Strategy examples:\n", block(ms.STRATEGY_EXAMPLES),
           "Stage 2 (thinking off, one call per `##` strategy section):\n", block(ms.APPLY)]
    tmp = f"{OUT_DIR}/prompts.md.tmp-{os.getpid()}"
    with open(tmp, "w") as f:
        f.write("\n".join(md))
    os.replace(tmp, f"{OUT_DIR}/prompts.md")
    print(f"wrote {OUT_DIR}/prompts.md")


# --- manifest.json ---------------------------------------------------------------------------------------------------

def build_manifest(a):
    stats = {}
    for f in glob.glob(f"{WORK_DIR}/filestats/*.json"):
        s = json.load(open(f))
        stats[s["file"]] = s
    files = {}
    for path in sorted(glob.glob(f"{OUT_DIR}/**/*", recursive=True)):
        rel = os.path.relpath(path, OUT_DIR)
        if os.path.isdir(path) or rel == "manifest.json" or ".tmp-" in rel:
            continue
        s = stats.get(rel)
        if s is None or s["bytes"] != os.path.getsize(path):
            assert not rel.endswith(".zst"), f"{rel}: no build stats (or stale)"
            h = hashlib.sha256(open(path, "rb").read()).hexdigest()
            s = {"file": rel, "lines": sum(1 for _ in open(path, "rb")), "uncompressed_bytes": os.path.getsize(path),
                 "bytes": os.path.getsize(path), "sha256": h}
        files[rel] = {k: s[k] for k in ("lines", "uncompressed_bytes", "bytes", "sha256")}
    folders = {}
    for rel, s in files.items():
        d = os.path.dirname(rel) or "."
        f = folders.setdefault(d, {"files": 0, "lines": 0, "uncompressed_bytes": 0, "bytes": 0})
        f["files"] += 1
        for k in ("lines", "uncompressed_bytes", "bytes"):
            f[k] += s[k]
    m = {"name": "multisample_dc", "created": time.strftime("%Y-%m-%d"), "compression": f"zstd level {ZSTD_LEVEL}",
         "script": "lingua-clean setup/build_release.py", "folders": folders, "files": files}
    tmp = f"{OUT_DIR}/manifest.json.tmp-{os.getpid()}"
    json.dump(m, open(tmp, "w"), indent=1)
    os.replace(tmp, f"{OUT_DIR}/manifest.json")  # atomic: the file may be read (e.g. uploaded) concurrently
    for d, f in sorted(folders.items()):
        print(f"{d}: {f['files']} files, {f['lines']:,} lines, {f['uncompressed_bytes'] / 1e9:.2f} GB -> "
              f"{f['bytes'] / 1e9:.2f} GB")


def main():
    global OUT_DIR, WORK_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["source", "eval", "synthetic", "validate", "dropstats", "thinkstats", "prompts", "manifest", "add"])
    ap.add_argument("--method", help="synthetic/<method> (METHODS gives the default exports)")
    ap.add_argument("--export", help="export of the method (default METHODS[method]['export'])")
    ap.add_argument("--export-2c", help="export used by the 2x-Chinchilla run if not --export")
    ap.add_argument("--runs", nargs="+", help="optional: assert that the export's meta.json lists exactly these runs")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--bytes-per-token", type=float, default=4.6, help="source/: line bytes per token (shard sizing)")
    a = ap.parse_args()
    OUT_DIR, WORK_DIR = os.path.abspath(a.out), os.path.abspath(a.work)
    assert OUT_DIR.startswith(f"{ROOT}/release/") and WORK_DIR.startswith(f"{ROOT}/release/")
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(WORK_DIR, exist_ok=True)
    if a.step == "source":
        build_source(a)
    elif a.step == "eval":
        build_eval(a)
    elif a.step == "synthetic":
        build_synthetic(a)
    elif a.step == "validate":
        validate(a)
    elif a.step == "dropstats":
        dropstats(a)
    elif a.step == "thinkstats":
        thinkstats(a)
    elif a.step == "prompts":
        build_prompts(a)
    elif a.step == "manifest":
        build_manifest(a)
    elif a.step == "add":
        build_synthetic(a)
        validate(a)
        dropstats(a)
        build_manifest(a)


OUT_DIR, WORK_DIR = OUT, WORK

if __name__ == "__main__":
    main()
