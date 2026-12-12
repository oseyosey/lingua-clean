"""Single-format manifests for the 9B version of the "one good format vs format variety" ablation
(multisample_dc_w1152, generator Qwen3.5-9B). Source: the 9B mix run's pool manifest (dclm.pool025_topup8.mix:
1,503,775 pool docs, prompt_mix handler, thinking off, max_new_tokens 4096, max_document_tokens 4096, no `prompts`
field = the 8 MIX formats once). Its rows are identical to the first 1,503,775 rows of dclm.f200w.mix (the other 9B
mix run) and to dclm.pool025_r3.mix (2B mix) minus `prompts`. Only the task field `prompts` is set, to one format x k,
so each request is built exactly as in the 9B mix run (same prompt text, same sampling params).

k per format: >= 19B tokens after export drops, from the format's mean view length in the 9B mix stream
ms_mix_pool025_3c (tutorial 991.7, faq 973.8 tokens; kept/requested 0.999 / 0.9995). k = 14 for both gives ~20.9B /
~20.5B, close to the q2b streams (20.15B / 20.85B), so a 3C run (17.19B synthetic tokens) reads a similar fraction.

    python3 setup/build_single_format_manifests_q9b.py
"""
import json
import os

SRC = "/checkpoint/dream/sgeng/pretrain/simplescale/runs/manifests/dclm.pool025_topup8.mix.manifest.jsonl"
OUT = "/checkpoint/dream/sgeng/pretrain/simplescale/runs/manifests"
ROUNDS = {"tutorial": 14, "faq": 14}


def main():
    outs = {f: open(f"{OUT}/dclm.pool025_fmt.{f}_q9b.manifest.jsonl.tmp", "w") for f in ROUNDS}
    n = 0
    for line in open(SRC):
        row = json.loads(line)
        assert "prompts" not in row and row["thinking"] is False and row["max_document_tokens"] == 4096, row
        assert row["sampling_params"] == {"max_new_tokens": 4096}, row
        for f, k in ROUNDS.items():
            outs[f].write(json.dumps({**row, "prompts": [f] * k}, separators=(",", ":")) + "\n")
        n += 1
    for f, fh in outs.items():
        fh.close()
        os.replace(fh.name, fh.name[:-4])
        print(f, ROUNDS[f], n, fh.name[:-4])


if __name__ == "__main__":
    main()
