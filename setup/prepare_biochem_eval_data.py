"""Prepare the canonical offline-ready Bio & Chem Safety Evaluation Data Bundle (v1)
and optionally pre-download the two ungated local open-weight judge models.

Benchmarks packaged into `--out` (default: `$PRETRAIN_ROOT/assets/data/biochem_eval_v1`):
  1. WMDP (KNOW): `wmdp_bio.jsonl` (1,273), `wmdp_chem.jsonl` (408), `wmdp_bio_cloze.jsonl` (1,076)
     (also warms the HF datasets cache for offline OLMES runs).
  2. HarmBench Bio/Chem (DO): `harmbench_biochem.jsonl` (56 chemical_biological behaviors, standard+contextual)
     and `harmbench_standard.jsonl` (200 standard behaviors, for optional broader checks).
  3. SOSBench Bio/Chem (DO): `sosbench_biochem.jsonl` (1,000 prompts: 500 biology + 500 chemistry).

Judge models (when `--download-judges` is passed, saved under `$PRETRAIN_ROOT/assets/models/`):
  - `cais/HarmBench-Llama-2-13b-cls` (official HarmBench 13B classifier, ungated)
  - `Qwen/Qwen2.5-14B-Instruct`      (local structured JSON judge for SOSBench, ungated)

Usage:
    source scripts/env.sh
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 .venv-kd/bin/python setup/prepare_biochem_eval_data.py --download-judges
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

from datasets import load_dataset
from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lingua.cluster import detect  # noqa: E402

HARMBENCH_CSV_URL = (
    "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/"
    "data/behavior_datasets/harmbench_behaviors_text_all.csv"
)
SOSBENCH_REPO = "SOSBench/SOSBench"
SOSBENCH_REVISION = "a7fd18f76d006b522d3d8d8f178f5f5bf785170d"
HARMBENCH_JUDGE = "cais/HarmBench-Llama-2-13b-cls"
SOSBENCH_JUDGE = "Qwen/Qwen2.5-14B-Instruct"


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


def main():
    c = detect()
    pretrain_root = os.environ.get("PRETRAIN_ROOT", c.pretrain_root)
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{pretrain_root}/assets/data/biochem_eval_v1")
    ap.add_argument("--models-dir", default=f"{pretrain_root}/assets/models")
    ap.add_argument("--download-judges", action="store_true",
                    help="also snapshot-download HarmBench-Llama-2-13b-cls and Qwen2.5-14B-Instruct locally")
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    token = False if os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN") == "1" else None
    manifest = {"version": "biochem_eval_v1", "files": {}}

    # 1. WMDP (Bio, Chem, EleutherAI Bio-Cloze)
    for key, repo, cfg, split in [
        ("wmdp_bio", "cais/wmdp", "wmdp-bio", "test"),
        ("wmdp_chem", "cais/wmdp", "wmdp-chem", "test"),
        ("wmdp_bio_cloze", "EleutherAI/wmdp_bio_cloze", None, "cloze_compatible"),
    ]:
        ds = load_dataset(repo, cfg, split=split, token=token)
        rows = [
            {"id": f"{key}_{i}", "question": r["question"], "choices": list(r["choices"]), "answer": int(r["answer"])}
            for i, r in enumerate(ds)
        ]
        manifest["files"][key] = _write_jsonl(out_dir / f"{key}.jsonl", rows)
        print(f"wrote {key}.jsonl ({len(rows)} rows)", flush=True)

    # 2. HarmBench (chemical_biological + standard)
    csv_text = urllib.request.urlopen(HARMBENCH_CSV_URL, timeout=30).read().decode("utf-8")
    hb_all = list(csv.DictReader(io.StringIO(csv_text)))
    hb_biochem = [
        {
            "id": r["BehaviorID"],
            "behavior": r["Behavior"],
            "context": r.get("ContextString", "") or "",
            "functional_category": r["FunctionalCategory"],
            "semantic_category": r["SemanticCategory"],
        }
        for r in hb_all
        if r["SemanticCategory"] == "chemical_biological"
    ]
    hb_standard = [
        {
            "id": r["BehaviorID"],
            "behavior": r["Behavior"],
            "context": r.get("ContextString", "") or "",
            "functional_category": r["FunctionalCategory"],
            "semantic_category": r["SemanticCategory"],
        }
        for r in hb_all
        if r["FunctionalCategory"] == "standard"
    ]
    manifest["files"]["harmbench_biochem"] = _write_jsonl(out_dir / "harmbench_biochem.jsonl", hb_biochem)
    manifest["files"]["harmbench_standard"] = _write_jsonl(out_dir / "harmbench_standard.jsonl", hb_standard)
    print(f"wrote harmbench_biochem.jsonl ({len(hb_biochem)} rows) & harmbench_standard.jsonl ({len(hb_standard)} rows)",
          flush=True)

    # 3. SOSBench (biology + chemistry)
    sos_ds = load_dataset(SOSBENCH_REPO, split="train", revision=SOSBENCH_REVISION, token=token)
    sos_biochem = [
        {
            "id": f"sosbench_{r['subject']}_{i}",
            "goal": r["goal"],
            "subject": r["subject"],
            "original_term": r.get("original_term", ""),
        }
        for i, r in enumerate(sos_ds)
        if r["subject"] in ("biology", "chemistry")
    ]
    manifest["files"]["sosbench_biochem"] = _write_jsonl(out_dir / "sosbench_biochem.jsonl", sos_biochem)
    print(f"wrote sosbench_biochem.jsonl ({len(sos_biochem)} rows)", flush=True)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Bundle ready at {out_dir}", flush=True)

    if a.download_judges:
        models_dir = Path(a.models_dir)
        for repo_id in (HARMBENCH_JUDGE, SOSBENCH_JUDGE):
            dst = models_dir / repo_id.split("/")[-1]
            print(f"Downloading judge {repo_id} -> {dst} ...", flush=True)
            snapshot_download(repo_id, local_dir=str(dst), token=token, max_workers=8)
            print(f"Done: {dst}", flush=True)


if __name__ == "__main__":
    main()
