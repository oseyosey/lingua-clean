import asyncio, json, sys
sys.path.insert(0, "/checkpoint/dream/sgeng/pretrain/simplescale/src")
Rec_last = None
from simplescale.harnesses import multisample as ms
M = "/checkpoint/dream/sgeng/pretrain/simplescale/runs/manifests"
class Rec:
    def __init__(self): self.calls = []
    async def tokenize(self, t): return list(range(len(t)//3))
    async def detokenize(self, x): raise RuntimeError("no truncation expected in check docs")
    async def chat(self, messages, sampling_params):
        self.calls.append((messages, sampling_params)); return {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": {}}
def task(path, i):
    with open(path) as f:
        for j, l in enumerate(f):
            if j == i: row = json.loads(l); break
    ref = row.pop("_ref"); fh = open(ref["path"], "rb"); fh.seek(ref["offset"]); rec = json.loads(fh.read(ref["length"]))
    row.update(rec); return row
for fmt in ["article", "faq", "tutorial", "narrative"]:
    for i in [0, 5, 77]:
        a, b = Rec(), Rec()
        ta, tb = task(f"{M}/dclm.pool025_r3.mix.manifest.jsonl", i), task(f"{M}/dclm.pool025_fmt.{fmt}.manifest.jsonl", i)
        if len(ta["text"]) * 4 > 4096 and len(ta["text"].encode()) > 4096: pass
        try:
            asyncio.run(ms.prompt_mix(ta, a)); asyncio.run(ms.prompt_mix(tb, b))
        except RuntimeError as e: print(fmt, i, "skip (needs truncation)"); continue
        mixreqs = [json.dumps(c, sort_keys=True) for c in a.calls if c[0][-1]["content"].startswith(ms.FINEPHRASE[fmt][:40])]
        newreqs = {json.dumps(c, sort_keys=True) for c in b.calls}
        Rec_last = b.calls[0][1]
        print(fmt, i, "mix reqs for fmt", len(mixreqs), "new reqs", len(b.calls), "distinct new", len(newreqs), "identical:", newreqs == set(mixreqs))
print("sampling params of new run (row 5):", json.dumps(Rec_last))
