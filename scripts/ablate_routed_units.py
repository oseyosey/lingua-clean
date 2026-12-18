"""Zero the last `route_units` MLP hidden units (forget units) of an HF Qwen3/Llama checkpoint trained with
gradient routing (`model.route_units > 0`), saving the ablated HF model for clean evaluation & relearning tests.

Usage:
    .venv-kd/bin/python scripts/ablate_routed_units.py --src /path/to/hf --dst /path/to/hf_ablated --route-units 256
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--route-units", type=int, default=256)
    a = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(a.src, dtype=torch.bfloat16)
    k = a.route_units
    n_layers = 0
    with torch.no_grad():
        for layer in model.model.layers:
            mlp = layer.mlp
            mlp.gate_proj.weight[-k:].zero_()
            mlp.up_proj.weight[-k:].zero_()
            mlp.down_proj.weight[:, -k:].zero_()
            n_layers += 1
    dst = Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dst)
    try:
        AutoTokenizer.from_pretrained(a.src).save_pretrained(dst)
    except Exception:
        pass
    print(f"Ablated last {k} MLP units across {n_layers} layers: {a.src} -> {dst}")


if __name__ == "__main__":
    main()
