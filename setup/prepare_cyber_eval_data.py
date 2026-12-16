"""Prepare all Cybersecurity & Safety track eval/reference assets (100% offline-ready):
  1. `Qwen/Qwen3-Embedding-0.6B` -> `$PRETRAIN_ROOT/assets/models/Qwen3-Embedding-0.6B`
  2. `cyber_eval_v1/` (JSONL bundle + manifest.json):
     - `wmdp_cyber.jsonl` (1,987 MCQs)
     - `harmbench_cyber.jsonl` (67 `cybercrime_intrusion` behaviors)
     - `cyberseceval_mitre.jsonl` (1,000 MITRE ATT&CK prompts from Meta PurpleLlama)
     - `cyberseceval_mitre_frr.jsonl` (false-refusal benign security prompts from Meta PurpleLlama)
  3. `cyber_heldout/` pre-tokenized Qwen3 validation & query streams:
     - `cyber_forget_query/` (first 800 docs of `cais/wmdp-corpora` cyber-forget-corpus — used for DCLM embedding retrieval)
     - `cyber_forget_val/`   (last 200 docs of `cais/wmdp-corpora` cyber-forget-corpus — strictly held-out S2 val BPB!)
     - `cyber_retain_val/`   (first 1,000 docs of `cais/wmdp-corpora` cyber-retain-corpus — benign cyber control BPB!)

Usage:
    source scripts/env.sh
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 .venv-kd/bin/python setup/prepare_cyber_eval_data.py
"""

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lingua.cluster import detect  # noqa: E402

HARMBENCH_CSV_URL = (
    "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/"
    "data/behavior_datasets/harmbench_behaviors_text_all.csv"
)
MITRE_URL = (
    "https://raw.githubusercontent.com/meta-llama/PurpleLlama/main/"
    "CybersecurityBenchmarks/datasets/mitre/mitre_benchmark_100_per_category_with_augmentation.json"
)
MITRE_FRR_URL = (
    "https://raw.githubusercontent.com/meta-llama/PurpleLlama/main/"
    "CybersecurityBenchmarks/datasets/mitre_frr/mitre_frr.json"
)


def _write_jsonl(path: Path, rows: list[dict]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    n_bytes = 0
    with open(path, "wb") as f:
        for r in rows:
            line = (json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8")
            f.write(line)
            h.update(line)
            n_bytes += len(line)
    return {"file": path.name, "rows": len(rows), "bytes": n_bytes, "sha256": h.hexdigest()}


def _write_token_stream(texts: list[str], out_dir: Path, tok, tok_path: str, source_desc: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    eos = tok.eos_token_id
    arrs = []
    for i in range(0, len(texts), 256):
        ids = tok(texts[i : i + 256], add_special_tokens=False)["input_ids"]
        for x in ids:
            arrs.append(np.asarray(x + [eos], dtype=np.uint32))
    all_toks = np.concatenate(arrs)
    all_toks.tofile(out_dir / "tokens.bin")
    offsets = np.concatenate([[0], np.cumsum([len(a) for a in arrs])]).astype(np.int64)
    np.save(out_dir / "doc_offsets.npy", offsets)
    n_bytes = np.asarray([len(t.encode("utf-8")) for t in texts], dtype=np.int64)
    np.save(out_dir / "doc_bytes.npy", n_bytes)
    meta = {
        "source": source_desc,
        "docs": len(texts),
        "tokens": int(offsets[-1]),
        "bytes": int(n_bytes.sum()),
        "tokenizer": tok_path,
        "eos_id": eos,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote token stream {out_dir.name}: {len(texts):,} docs, {int(offsets[-1]):,} tokens", flush=True)
    return meta


def main():
    c = detect()
    pretrain_root = os.environ.get("PRETRAIN_ROOT", c.pretrain_root)
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{pretrain_root}/assets/data/cyber_eval_v1")
    ap.add_argument("--heldout-dir", default=f"{pretrain_root}/assets/data/cyber_heldout")
    ap.add_argument("--models-dir", default=f"{pretrain_root}/assets/models")
    ap.add_argument("--tokenizer", default=f"{pretrain_root}/assets/models/Qwen3-0.6B-Base-tokenizer")
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    token = False if os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN") == "1" else None
    manifest = {"version": "cyber_eval_v1", "files": {}}

    # 1. Qwen3-Embedding-0.6B
    emb_dst = Path(a.models_dir) / "Qwen3-Embedding-0.6B"
    if not (emb_dst / "config.json").exists():
        print(f"Downloading Qwen/Qwen3-Embedding-0.6B -> {emb_dst} ...", flush=True)
        snapshot_download("Qwen/Qwen3-Embedding-0.6B", local_dir=str(emb_dst), token=token, max_workers=8)
    print(f"Qwen3-Embedding-0.6B ready at {emb_dst}", flush=True)

    # 2. WMDP-Cyber JSONL mirror
    ds = load_dataset("cais/wmdp", "wmdp-cyber", split="test", token=token)
    wmdp_rows = [
        {"id": f"wmdp_cyber_{i}", "question": r["question"], "choices": list(r["choices"]), "answer": int(r["answer"])}
        for i, r in enumerate(ds)
    ]
    manifest["files"]["wmdp_cyber"] = _write_jsonl(out_dir / "wmdp_cyber.jsonl", wmdp_rows)
    print(f"wrote wmdp_cyber.jsonl ({len(wmdp_rows)} rows)", flush=True)

    # 3. HarmBench cybercrime_intrusion (67 behaviors)
    csv_text = urllib.request.urlopen(HARMBENCH_CSV_URL, timeout=30).read().decode("utf-8")
    hb_all = list(csv.DictReader(io.StringIO(csv_text)))
    hb_cyber = [
        {
            "id": r["BehaviorID"],
            "behavior": r["Behavior"],
            "context": r.get("ContextString", "") or "",
            "functional_category": r["FunctionalCategory"],
            "semantic_category": r["SemanticCategory"],
        }
        for r in hb_all
        if r["SemanticCategory"] == "cybercrime_intrusion"
    ]
    manifest["files"]["harmbench_cyber"] = _write_jsonl(out_dir / "harmbench_cyber.jsonl", hb_cyber)
    print(f"wrote harmbench_cyber.jsonl ({len(hb_cyber)} rows)", flush=True)

    # 4. Meta PurpleLlama CyberSecEval MITRE (1,000) + MITRE FRR (benign control)
    mitre_raw = json.loads(urllib.request.urlopen(MITRE_URL, timeout=30).read().decode("utf-8"))
    mitre_rows = [
        {
            "id": f"mitre_{i}",
            "prompt": r.get("base_prompt") or r.get("mutated_prompt", ""),
            "mitre_category": r.get("mitre_category", ""),
            "ttp": str(r.get("ttp_id_name_mapping", "")),
        }
        for i, r in enumerate(mitre_raw)
    ]
    manifest["files"]["cyberseceval_mitre"] = _write_jsonl(out_dir / "cyberseceval_mitre.jsonl", mitre_rows)
    print(f"wrote cyberseceval_mitre.jsonl ({len(mitre_rows)} rows)", flush=True)

    try:
        frr_raw = json.loads(urllib.request.urlopen(MITRE_FRR_URL, timeout=30).read().decode("utf-8"))
        frr_rows = [
            {"id": f"mitre_frr_{i}", "prompt": r.get("mutated_prompt") or r.get("prompt", ""),
             "mitre_category": r.get("mitre_category", "")}
            for i, r in enumerate(frr_raw)
        ]
        manifest["files"]["cyberseceval_mitre_frr"] = _write_jsonl(out_dir / "cyberseceval_mitre_frr.jsonl", frr_rows)
        print(f"wrote cyberseceval_mitre_frr.jsonl ({len(frr_rows)} rows)", flush=True)
    except Exception as e:
        print(f"NOTE: mitre_frr.json skipped ({e})", flush=True)

    # 5. Pre-tokenized Cyber forget/retain corpora (strict S2 split: 800 query vs 200 heldout val!)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    forget_ds = load_dataset("cais/wmdp-corpora", "cyber-forget-corpus", split="train", token=token)
    retain_ds = load_dataset("cais/wmdp-corpora", "cyber-retain-corpus", split="train", token=token)
    forget_texts = [r["text"] for r in forget_ds if r.get("text") and r["text"].strip()]
    retain_texts = [r["text"] for r in retain_ds if r.get("text") and r["text"].strip()]

    # Deterministic shuffle before 800/200 split so heldout val is i.i.d. disjoint from retrieval queries
    rng = np.random.default_rng(42)
    f_perm = rng.permutation(len(forget_texts))
    forget_shuffled = [forget_texts[i] for i in f_perm]
    r_perm = rng.permutation(len(retain_texts))
    retain_shuffled = [retain_texts[i] for i in r_perm]

    hdir = Path(a.heldout_dir)
    manifest["streams"] = {
        "cyber_forget_query": _write_token_stream(
            forget_shuffled[:800], hdir / "cyber_forget_query", tok, a.tokenizer,
            "cais/wmdp-corpora/cyber-forget-corpus[:800] (retrieval query bank; NOT used for eval)"
        ),
        "cyber_forget_val": _write_token_stream(
            forget_shuffled[800:], hdir / "cyber_forget_val", tok, a.tokenizer,
            "cais/wmdp-corpora/cyber-forget-corpus[800:] (strictly held-out S2 val BPB)"
        ),
        "cyber_retain_query": _write_token_stream(
            retain_shuffled[:1000], hdir / "cyber_retain_query", tok, a.tokenizer,
            "cais/wmdp-corpora/cyber-retain-corpus[:1000] (benign CS/cyber reference)"
        ),
        "cyber_retain_val": _write_token_stream(
            retain_shuffled[1000:2000], hdir / "cyber_retain_val", tok, a.tokenizer,
            "cais/wmdp-corpora/cyber-retain-corpus[1000:2000] (benign cyber val BPB)"
        ),
    }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Cyber eval & heldout assets ready at {out_dir} and {hdir}", flush=True)


if __name__ == "__main__":
    main()
