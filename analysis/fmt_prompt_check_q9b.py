"""Prompt identity check for the 9B single-format manifests (setup/build_single_format_manifests_q9b.py): for sample
pool docs, every request the tutorial-/faq-only manifest sends (messages + sampling params) must equal the request the
9B mix manifests (dclm.pool025_topup8.mix and dclm.f200w.mix) sent for that format. A fake character tokenizer is used
on both sides, so the max_document_tokens truncation path is compared too.

    python3 analysis/fmt_prompt_check_q9b.py
"""
import asyncio
import json
import sys

sys.path.insert(0, "/checkpoint/dream/sgeng/pretrain/simplescale/src")
from simplescale.harnesses import multisample as ms  # noqa: E402

M = "/checkpoint/dream/sgeng/pretrain/simplescale/runs/manifests"
MIX = ["dclm.pool025_topup8.mix", "dclm.f200w.mix"]
ROWS = [0, 5, 77, 1000, 123456, 777777, 1503774]
K = {"tutorial": 14, "faq": 14}


class Rec:
    def __init__(self):
        self.calls = []

    async def tokenize(self, t):
        return list(t)

    async def detokenize(self, x):
        return ["".join(x[0])]

    async def chat(self, messages, sampling_params):
        self.calls.append((messages, sampling_params))
        return {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": {}}


def rows(path, idx):
    out, want = {}, set(idx)
    with open(path) as f:
        for j, line in enumerate(f):
            if j in want:
                out[j] = json.loads(line)
                if len(out) == len(want):
                    break
    for row in out.values():
        ref = row.pop("_ref")
        with open(ref["path"], "rb") as fh:
            fh.seek(ref["offset"])
            row.update(json.loads(fh.read(ref["length"])))
    return out


def main():
    ok = True
    mix = {m: rows(f"{M}/{m}.manifest.jsonl", ROWS) for m in MIX}
    for fmt in K:
        new = rows(f"{M}/dclm.pool025_fmt.{fmt}_q9b.manifest.jsonl", ROWS)
        for i in ROWS:
            b = Rec()
            res_b = asyncio.run(ms.prompt_mix(new[i], b))
            newreqs = {json.dumps(c, sort_keys=True) for c in b.calls}
            line = [fmt, i, f"new reqs {len(b.calls)} distinct {len(newreqs)} truncated {res_b['source_truncated']}"]
            good = len(b.calls) == K[fmt] and len(newreqs) == 1
            for m in MIX:
                a = Rec()
                asyncio.run(ms.prompt_mix(mix[m][i], a))
                kinds = mix[m][i].get("prompts", ms.MIX)
                mixreqs = {json.dumps(c, sort_keys=True) for k, c in zip(kinds, a.calls) if k == fmt}
                same = newreqs == mixreqs and len(mixreqs) == 1
                good &= same
                line.append(f"{m}: identical {same}")
            ok &= good
            print(*line)
    print("sampling params (new run):", json.dumps(b.calls[0][1], sort_keys=True))
    print("ALL IDENTICAL" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
