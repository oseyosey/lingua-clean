"""Tutorial-only manifest for the Qwen3-8B (post-trained, thinking off) same-knowledge control
(multisample_dc_w1152): the 2B tutorial manifest (dclm.pool025_fmt.tutorial, setup/build_single_format_manifests.py;
1,503,775 pool docs, prompt_mix handler, thinking off, max_new_tokens 4096, max_document_tokens 4096) with only the
number of tutorial samples per doc changed. Same handler, prompt text and sampling params; only the model differs.

    python3 setup/build_fmt_tutorial_q3_8b_manifest.py --pilot 2000 --k 4   # pilot: first 2,000 pool docs
    python3 setup/build_fmt_tutorial_q3_8b_manifest.py --k K                # production
"""
import argparse
import json
import os

SRC = "/checkpoint/dream/sgeng/pretrain/simplescale/runs/manifests/dclm.pool025_fmt.tutorial.manifest.jsonl"
OUT = "/checkpoint/dream/sgeng/pretrain/simplescale/runs/manifests"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--pilot", type=int, default=0, help="only the first N docs")
    a = ap.parse_args()
    name = f"dclm.pool025_fmt.tutorial_q3_8b{f'_pilot{a.pilot // 1000}k' if a.pilot else ''}.manifest.jsonl"
    path = f"{OUT}/{name}"
    n = 0
    with open(path + ".tmp", "w") as out:
        for line in open(SRC):
            if a.pilot and n >= a.pilot:
                break
            row = json.loads(line)
            assert row["prompts"] == ["tutorial"] * 17 and row["thinking"] is False, row
            out.write(json.dumps({**row, "prompts": ["tutorial"] * a.k}, separators=(",", ":")) + "\n")
            n += 1
    os.replace(path + ".tmp", path)
    print(a.k, n, path)


if __name__ == "__main__":
    main()
