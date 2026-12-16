"""One pass of the data-constrained ladder orchestrator (setup/make_dataconstrained_configs.py manifest).

For every manifest run whose name matches --select: skip it if finished (final checkpoint saved) or queued/running;
launch a main run right away and a decay branch once its source checkpoint is complete. A run is (re)launched at
most --max-launches times (counted in logs/dataconstrained/launches/), so a deterministic failure is reported instead
of retried forever. Prints one line per action; silent when there is nothing to do.

    python3 scripts/dataconstrained_orchestrate.py --select '^w512_s1_' [--group data_constrainedv2] [--dry-run]
"""

import argparse
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lingua.cluster import detect  # noqa: E402

GROUP = "qwen3_ladder_dataconstrained"  # or data_constrainedv2 (--group)
CLUSTER = detect()
PRETRAIN_ROOT = os.environ.get("PRETRAIN_ROOT", CLUSTER.pretrain_root)
COUNTS = f"{PRETRAIN_ROOT}/logs/dataconstrained/launches"


def ckpt_done(path):
    return os.path.isfile(f"{path}/.metadata") and os.path.isfile(f"{path}/train_state_00000.json")


def resolve(p):
    return p.replace("${oc.env:MIDTRAIN_ROOT}", f"{PRETRAIN_ROOT}/lingua-runs/runs/midtrain")


def launch(entry, dry, group):
    """Submit one run, sized for this cluster (lingua/cluster.py). Manifest `qos`: omitted = the profile's default
    QoS, "high" = its high-priority QoS, anything else = that QoS verbatim. Manifest `env`: extra environment."""
    c, gpus = CLUSTER, entry["gpus"]
    # Spread the run evenly over the fewest nodes, so the DP world size (and thus the global batch) is exactly
    # `gpus`: 12 GPUs is 3x4 on Dalton but 2x6 on 8-GPU nodes, not 2x8.
    nnodes = -(-gpus // c.gpus_per_node)
    per_node = gpus // nnodes
    if per_node * nnodes != gpus:
        return f"FAILED: {gpus} GPUs do not split evenly over {nnodes} nodes of {c.gpus_per_node}"
    qos = entry.get("qos") or c.qos
    qos = c.high_qos if qos == "high" else qos
    env = {k: v for k, v in os.environ.items() if k.lower() not in ("http_proxy", "https_proxy")}
    env.update(CONFIG=f"experiments/{group}/{entry['name']}", NNODES=str(nnodes),
               GPUS_PER_NODE=str(per_node), CPUS_PER_NODE=str(c.cpus_per_gpu * per_node),
               MEM_PER_NODE=f"{c.mem_per_gpu_gb * per_node}G", STEPS_OVERRIDE=str(entry["steps"]),
               TIME_LIMIT="3-00:00:00", SLURM_EXCLUDE=c.exclude, SLURM_QOS=qos, SBATCH_QOS=qos)
    env.update(entry.get("env", {}))  # per-run switches, e.g. LINGUA_TEACHER_FP8=1 for KD runs
    if dry:
        return "dry-run"
    cmd = f"cd {ROOT} && source scripts/env.sh >/dev/null && bash scripts/launch_pretrain.sh"
    out = subprocess.run(["bash", "-c", cmd], env=env, capture_output=True, text=True).stdout
    m = re.search(r"Submitted batch job (\d+)", out)
    return m.group(1) if m else f"FAILED: {out[-300:]}"


def launch_eval(entry, group):
    env = {k: v for k, v in os.environ.items() if k.lower() not in ("http_proxy", "https_proxy", "hf_token")}
    env["PYTHONPATH"] = ROOT
    cmd = (f"cd {ROOT} && source scripts/env.sh >/dev/null && .venv-kd/bin/python scripts/launch_eval_for_ckpt.py "
           f"apps/main/configs/experiments/{group}/{entry['name']}.yaml {entry['steps']}")
    out = subprocess.run(["bash", "-c", cmd], env=env, capture_output=True, text=True)
    return "ok" if "launched eval" in out.stdout else f"FAILED: {(out.stdout + out.stderr)[-300:]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", default="^$", help="regex on run names to manage")
    ap.add_argument("--max-launches", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--group", default=GROUP)
    a = ap.parse_args()
    manifest = json.load(open(f"{ROOT}/apps/main/configs/experiments/{a.group}/manifest.json"))
    runs = f"{PRETRAIN_ROOT}/lingua-runs/runs/midtrain/experiments/{a.group}"
    active = set(subprocess.run(["squeue", "-u", os.environ["USER"], "-h", "-o", "%j"], capture_output=True,
                                text=True).stdout.split())
    os.makedirs(COUNTS, exist_ok=True)
    sel = re.compile(a.select)
    for name, e in sorted(manifest.items()):
        if not sel.search(name):
            continue
        if f"lingua_clean_pt_experiments_{a.group}_{name}" in active:
            continue  # queued or running (or finishing: the eval launch follows the final save)
        if os.path.isfile(f"{runs}/{name}/evals/{e['steps']:010d}/validation.json"):
            continue  # trained and evaluated (its checkpoints may have been pruned to consolidated weights only)
        if ckpt_done(f"{runs}/{name}/checkpoints/{e.get('done_step', e['steps']):010d}"):  # done_step: stop_step trunk
            # Trained; make sure its eval was launched (a failed launch or a preemption right after the final save
            # leaves no evals/<step> folder).
            if not e.get("no_eval") and not os.path.isdir(f"{runs}/{name}/evals/{e['steps']:010d}") and not a.dry_run:
                print(f"launching missing eval for {name}: {launch_eval(e, a.group)}")
            continue
        if "branch_from" in e and not ckpt_done(resolve(e["branch_from"])):
            continue  # its main run hasn't reached the branch point yet
        cpath = f"{COUNTS}/{name}"
        n = int(open(cpath).read()) if os.path.exists(cpath) else 0
        if n >= a.max_launches:
            print(f"GIVING UP on {name} (launched {n} times)")
            continue
        job = launch(e, a.dry_run, a.group)
        if not a.dry_run:
            with open(cpath, "w") as f:
                f.write(str(n + 1))
        print(f"{'re' if n else ''}launched {name} ({e['gpus']} GPU, {e['steps']} steps): {job}")


if __name__ == "__main__":
    main()
