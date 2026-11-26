"""
complexity.py

Measure what each network variant costs: parameters, floating-point
operations and inference speed. A gain in mIoU only means something next to
the price paid for it, so these numbers go in the results table of the paper.

Operations are counted with PyTorch's FlopCounterMode on one 512x512 image
and reported in GFLOPs, counting a multiply-add as two operations. Speed is
the mean time of a forward pass after warm-up, with GPU work synchronised so
the clock measures the computation and not just its launch.
"""

import argparse
import json
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from models import build_model, count_parameters

VARIANTS = {
    "base": dict(attention="none"),
    "se": dict(attention="se"),
    "scse": dict(attention="scse"),
    "cbam": dict(attention="cbam"),
    "ca": dict(attention="ca"),
    "ca-skip": dict(attention="ca", skip_attention=True),
    "strip": dict(strip_pooling=True),
    "full": dict(attention="ca", skip_attention=True, strip_pooling=True,
                 boundary_head=True),
}


def measure(name, options, size, repeats, device):
    """
    Measure one variant.

    Args:
        name (str): label of the variant.
        options (dict): keyword arguments for build_model.
        size (int): side of the square test input.
        repeats (int): number of timed forward passes.
        device (str): "cuda" or "cpu".

    Returns:
        dict: parameters at inference (millions), GFLOPs and milliseconds
        per image.
    """
    model = build_model(pretrained=False, **options).to(device).eval()
    image = torch.randn(1, 3, size, size, device=device)
    with torch.no_grad():
        with FlopCounterMode(display=False) as counter:
            model(image)
        gflops = counter.get_total_flops() / 1e9
        for _ in range(5):
            model(image)
        if device == "cuda":
            torch.cuda.synchronize()
        started = time.time()
        for _ in range(repeats):
            model(image)
        if device == "cuda":
            torch.cuda.synchronize()
        milliseconds = (time.time() - started) / repeats * 1000
    return {"variant": name,
            "params_m": count_parameters(model, inference_only=True) / 1e6,
            "gflops": gflops, "ms_per_image": milliseconds}


def main():
    """Measure every variant and write complexity.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="complexity.json")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [measure(n, o, args.size, args.repeats, device) for n, o in VARIANTS.items()]
    with open(args.out, "w") as f:
        json.dump({"device": device, "input_size": args.size, "rows": rows}, f, indent=2)
    for r in rows:
        print(f"{r['variant']:8s} {r['params_m']:6.2f}M {r['gflops']:7.1f} GFLOPs {r['ms_per_image']:7.1f} ms")


if __name__ == "__main__":
    main()
