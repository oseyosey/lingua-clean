"""Single-format manifests for the "one good format vs format variety" ablation (multisample_dc_w1152, generator
Qwen3.5-2B): the 2B mix run's manifest (dclm.pool025_r3.mix: 1,503,775 pool docs, prompt_mix, thinking off,
max_new_tokens 4096, max_document_tokens 4096) with only the task field `prompts` changed from the 8 MIX formats x 3 to
one format x k. Same handler (simplescale.harnesses.multisample:prompt_mix), so each request is built exactly as in
the mix run (same prompt text, same sampling params); only which format every sample uses differs.

k per format: >= ~20B tokens after export drops, from the format's mean view length in ms_mix_q2b_pool025 (a 3C run
reads (2/3) x 24,588 x 1,048,576 = 17.2B synthetic tokens).

    python3 setup/build_single_format_manifests.py
"""
import json
import os

SRC = "/checkpoint/dream/sgeng/pretrain/simplescale/runs/manifests/dclm.pool025_r3.mix.manifest.jsonl"
OUT = "/checkpoint/dream/sgeng/pretrain/simplescale/runs/manifests"
# format -> samples per doc (mean view tokens in the 2B mix stream: article 1134, faq 868, tutorial 790, narrative 445)
ROUNDS = {"article": 12, "faq": 16, "tutorial": 17, "narrative": 30}


def main():
    outs = {f: open(f"{OUT}/dclm.pool025_fmt.{f}.manifest.jsonl.tmp", "w") for f in ROUNDS}
    n = 0
    for line in open(SRC):
        row = json.loads(line)
        for f, k in ROUNDS.items():
            outs[f].write(json.dumps({**row, "prompts": [f] * k}, separators=(",", ":")) + "\n")
        n += 1
    for f, fh in outs.items():
        fh.close()
        os.replace(fh.name, fh.name[:-4])
        print(f, ROUNDS[f], n, fh.name[:-4])


if __name__ == "__main__":
    main()
