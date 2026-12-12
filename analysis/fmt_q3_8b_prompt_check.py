"""Prompt identity check for the Qwen3-8B tutorial run vs the Qwen3.5-2B tutorial run (fmt_prompt_check.py pattern).

Builds every request prompt_mix sends for the same pool rows from both manifests (dclm.pool025_fmt.tutorial vs
dclm.pool025_fmt.tutorial_q3_8b) with a recording fake LLM and checks that the set of distinct requests (messages +
sampling params, incl. chat_template_kwargs) is identical; only the number of samples per doc may differ. Truncation
of long sources uses the server's tokenizer (Qwen3.5 vs Qwen3), so it is replaced here by one fake tokenizer for both.

    python3 analysis/fmt_q3_8b_prompt_check.py [N_ROWS]
"""
import asyncio
import itertools
import json
import sys

sys.path.insert(0, "/checkpoint/dream/sgeng/pretrain/simplescale/src")
from simplescale.harnesses import multisample as ms  # noqa: E402

M = "/checkpoint/dream/sgeng/pretrain/simplescale/runs/manifests"
A = f"{M}/dclm.pool025_fmt.tutorial.manifest.jsonl"
B = sys.argv[2] if len(sys.argv) > 2 else f"{M}/dclm.pool025_fmt.tutorial_q3_8b.manifest.jsonl"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300


class Rec:
    def __init__(self):
        self.calls = []

    async def tokenize(self, t):  # fake, identical for both runs
        return [ord(c) for c in t]

    async def detokenize(self, x):
        return ["".join(map(chr, x[0]))]

    async def chat(self, messages, sampling_params):
        self.calls.append(json.dumps((messages, sampling_params), sort_keys=True))
        return {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": {}}


def load(row):
    ref = row.pop("_ref")
    with open(ref["path"], "rb") as fh:
        fh.seek(ref["offset"])
        row.update(json.loads(fh.read(ref["length"])))
    return row


ok = n = 0
ks = set()
params = None
for la, lb in itertools.islice(zip(open(A), open(B)), N):
    ra, rb = json.loads(la), json.loads(lb)
    assert ra["_ref"] == rb["_ref"], (ra["_ref"], rb["_ref"])
    a, b = Rec(), Rec()
    asyncio.run(ms.prompt_mix(load(ra), a))
    asyncio.run(ms.prompt_mix(load(rb), b))
    ks.add((len(a.calls), len(b.calls)))
    ok += set(a.calls) == set(b.calls) and len(set(a.calls)) == 1
    n += 1
    params = json.loads(b.calls[0])[1]
print(f"rows {n}, identical request sets {ok}, (2B, 8B) requests per doc {sorted(ks)}")
print("sampling params (8B run):", json.dumps(params))
print("prompt head:", json.loads(b.calls[0])[0][0]["content"][:330].replace("\n", "\\n"))
