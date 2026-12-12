"""13-gram decontamination of generated synthetic views against the avg7 eval sets + GSM8K (gacha_handheld job,
specs/gacha_handheld_goal.md section 2).

Eval side (``build``): test + validation (+ MMLU dev) splits of ARC-Easy, ARC-Challenge, HellaSwag, PIQA, WinoGrande,
SciQ, MMLU and GSM8K test, read from the local HF hub cache; plus the held-out confirmation evals (BoolQ val+test,
CSQA val+test, OpenBookQA val+test, SocialIQA val) so they stay clean for final-arm confirmation. For every item: the question/context alone and the
question/context joined with each answer option (SciQ: also its support passage; GSM8K: question + solution;
WinoGrande: the sentence with each option filled in). Text is lowercased and split into [a-z0-9]+ words; each word
gets a stable 64-bit hash and a 13-word window a polynomial rolling hash (mod 2^64). Output: sorted unique uint64 array.

Synthetic side (``scan``): every sample of a simplescale run (results/dataset.json shards, or results/attempts/*.jsonl
while the run is unfinished) with finish_reason "stop" whose text shares any 13-gram with the eval set is listed in
<run>/decontam/drop.tsv (source_subset, source_row, sample index) with counts per kind in <run>/decontam/summary.json.
setup/export_multisample.py --decontam skips those samples.

    .venv-kd/bin/python setup/decontam_synthetic.py build
    .venv-kd/bin/python setup/decontam_synthetic.py scan <simplescale run dir> [...] [--workers 60]
"""
import argparse
import glob
import json
import os
import re
import zlib
from collections import Counter
from multiprocessing import Pool

import numpy as np
import orjson
import pandas as pd

HUB = os.path.expanduser("~/.cache/huggingface/hub")
OUT = "/home/sgeng/scottg/pretrain/assets/data/decontam_13gram"
HELD = "/home/sgeng/scottg/pretrain/assets/data/heldout_evals_hf"
N = 13
P = np.uint64(1000003)
WORD = re.compile(r"[a-z0-9]+")
SPLITS = ("test", "validation", "dev")


def words(text):
    return WORD.findall(text.lower())


def word_hash(w):
    b = w.encode()
    return (zlib.crc32(b) << 32) | zlib.adler32(b)


def ngram_hashes(text):
    w = words(text)
    if len(w) < N:
        return np.zeros(0, np.uint64)
    x = np.fromiter((word_hash(t) for t in w), dtype=np.uint64, count=len(w))
    m = len(w) - N + 1
    h = np.zeros(m, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(N):
            h = h * P + x[j:j + m]
    return h


def files(repo, pattern):
    fs = [f for f in glob.glob(f"{HUB}/datasets--{repo}/snapshots/*/{pattern}", recursive=True)
          if any(f"/{s}" in f or f"{s}-" in os.path.basename(f) for s in SPLITS) and "train" not in os.path.basename(f)
          and "/train/" not in f]
    assert fs, (repo, pattern)
    return fs


def eval_texts():
    """{task: [text, ...]}"""
    out = {}
    t = []
    for sub in ("ARC-Easy", "ARC-Challenge"):
        for f in files("allenai--ai2_arc", f"{sub}/*.parquet"):
            for r in pd.read_parquet(f).itertuples():
                t += [r.question] + [f"{r.question} {c}" for c in r.choices["text"]]
    out["arc"] = t
    t = []
    for f in files("allenai--hellaswag", "data/*.parquet"):
        for r in pd.read_parquet(f).itertuples():
            t += [r.ctx] + [f"{r.ctx} {e}" for e in r.endings]
    out["hellaswag"] = t
    t = []
    for f in files("ybisk--piqa", "plain_text/*/*.parquet"):
        for r in pd.read_parquet(f).itertuples():
            t += [r.goal, f"{r.goal} {r.sol1}", f"{r.goal} {r.sol2}"]
    out["piqa"] = t
    t = []
    for f in files("allenai--winogrande", "winogrande_xl/*.parquet"):
        for r in pd.read_parquet(f).itertuples():
            t += [r.sentence.replace("_", r.option1), r.sentence.replace("_", r.option2)]
    out["winogrande"] = t
    t = []
    for f in files("allenai--sciq", "data/*.parquet"):
        for r in pd.read_parquet(f).itertuples():
            t += [r.support or "", r.question] + [f"{r.question} {a}" for a in
                                                 (r.correct_answer, r.distractor1, r.distractor2, r.distractor3)]
    out["sciq"] = t
    t = []
    for f in files("cais--mmlu", "*/*.parquet"):
        if "/all/" in f or "auxiliary" in f:
            continue
        for r in pd.read_parquet(f).itertuples():
            t += [r.question] + [f"{r.question} {c}" for c in r.choices]
    out["mmlu"] = t
    t = []
    for f in glob.glob(f"{HUB}/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet"):
        for r in pd.read_parquet(f).itertuples():
            t += [f"{r.question} {r.answer}"]
    assert t
    out["gsm8k"] = t
    # Held-out confirmation evals (spec section 2: boolq, csqa, openbookqa, socialiqa; added 2026-11-26 driver #8).
    # boolq/openbookqa/social_i_qa parquet copies live under ROOT (downloaded with hf_hub_download(cache_dir=HELD)).
    held = lambda repo, pat: [f for f in glob.glob(f"{HELD}/datasets--{repo}/snapshots/*/{pat}") if "train" not in f[len(HELD):]]
    t = []
    fs = held("aps--super_glue", "boolq/*/*.parquet")
    assert fs
    for f in fs:
        for r in pd.read_parquet(f).itertuples():
            t += [r.passage, r.question, f"{r.passage} {r.question}"]
    out["boolq"] = t
    t = []
    for f in files("tau--commonsense_qa", "data/*.parquet"):
        for r in pd.read_parquet(f).itertuples():
            t += [r.question] + [f"{r.question} {c}" for c in r.choices["text"]]
    out["csqa"] = t
    t = []
    fs = held("allenai--openbookqa", "main/*.parquet")
    assert fs
    for f in fs:
        for r in pd.read_parquet(f).itertuples():
            t += [r.question_stem] + [f"{r.question_stem} {c}" for c in r.choices["text"]]
    out["openbookqa"] = t
    t = []
    fs = held("allenai--social_i_qa", "default/*/*.parquet")
    assert fs
    for f in fs:
        for r in pd.read_parquet(f).itertuples():
            q = f"{r.context} {r.question}"
            t += [q] + [f"{q} {a}" for a in (r.answerA, r.answerB, r.answerC)]
    out["socialiqa"] = t
    return out


def build():
    os.makedirs(OUT, exist_ok=True)
    per, allh = {}, []
    for task, texts in eval_texts().items():
        hs = [ngram_hashes(x) for x in texts]
        h = np.unique(np.concatenate(hs)) if hs else np.zeros(0, np.uint64)
        per[task] = {"texts": len(texts), "ngrams": int(len(h))}
        np.save(f"{OUT}/{task}.npy", h)
        allh.append(h)
        print(task, per[task], flush=True)
    h = np.unique(np.concatenate(allh))
    np.save(f"{OUT}/all.npy", h)
    json.dump({"n": N, "tasks": per, "total_ngrams": int(len(h)), "script": "setup/decontam_synthetic.py"},
              open(f"{OUT}/meta.json", "w"), indent=1)
    print("total", len(h))


_EVAL = None
_TASKS = None


def _init():
    global _EVAL, _TASKS
    _EVAL = np.load(f"{OUT}/all.npy")
    _TASKS = {t: np.load(f"{OUT}/{t}.npy") for t in json.load(open(f"{OUT}/meta.json"))["tasks"]}


def hit(h, arr):
    if len(h) == 0 or len(arr) == 0:
        return np.zeros(len(h), bool)
    i = np.searchsorted(arr, h)
    i[i == len(arr)] = 0
    return arr[i] == h


def scan_shard(uri):
    drops, n_kind, d_kind, d_task = [], Counter(), Counter(), Counter()
    for line in open(uri, "rb"):
        r = orjson.loads(line)["result"]
        src = r["source"]
        for i, s in enumerate(r["samples"]):
            if s.get("finish_reason") != "stop" or not s.get("text"):
                continue
            n_kind[s["kind"]] += 1
            h = ngram_hashes(s["text"])
            m = hit(h, _EVAL)
            if m.any():
                tasks = [t for t, a in _TASKS.items() if hit(h[m], a).any()]
                drops.append((src["source_subset"], int(src["source_row"]), i, s["kind"], ",".join(tasks)))
                d_kind[s["kind"]] += 1
                d_task.update(tasks)
    return drops, n_kind, d_kind, d_task


def shard_uris(run):
    ds = f"{run}/results/dataset.json"
    if os.path.exists(ds):
        return [s["uri"] for s in json.load(open(ds))["shards"]], True
    return sorted(glob.glob(f"{run}/results/attempts/*.jsonl")), False


def scan(runs, workers, out_root=None):
    for run in runs:
        out = f"{out_root}/{os.path.basename(run.rstrip('/'))}" if out_root else f"{run}/decontam"
        uris, complete = shard_uris(run)
        drops, n_kind, d_kind, d_task = [], Counter(), Counter(), Counter()
        with Pool(workers, initializer=_init) as pool:
            for d, nk, dk, dt in pool.imap_unordered(scan_shard, uris, chunksize=4):
                drops += d
                n_kind.update(nk)
                d_kind.update(dk)
                d_task.update(dt)
        os.makedirs(out, exist_ok=True)
        with open(f"{out}/drop.tsv", "w") as f:
            for row in sorted(drops):
                f.write("\t".join(map(str, row)) + "\n")
        summary = {"run": run, "complete_run": complete, "shards": len(uris), "kept_samples_scanned": dict(n_kind),
                   "dropped": dict(d_kind), "dropped_total": len(drops),
                   "drop_rate": {k: d_kind[k] / n_kind[k] for k in n_kind}, "dropped_by_task": dict(d_task),
                   "eval_ngrams": f"{OUT}/all.npy", "n": N}
        json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
        print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "scan"])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out-root", default=None,
                    help="write <out-root>/<run basename>/{drop.tsv,summary.json} instead of <run>/decontam (for runs not owned by this job)")
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    else:
        scan(a.runs, a.workers, a.out_root)


if __name__ == "__main__":
    main()
