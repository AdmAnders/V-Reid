"""Measure parameters, FLOPs and latency (paper Table 7). Nothing is estimated: FLOPs are counted
with torch.utils.flop_counter on one forward pass, latency is the mean over --runs forward passes.

python tools/profile_model.py --dataset vehicleid --sizes 224 384 480
"""
import argparse
import os
import sys
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opvreid.config import get_config         # noqa: E402
from opvreid.models import build_model        # noqa: E402

VARIANTS = {"baseline": dict(use_gfam=False, use_glpe=False), "baseline+ot-gfam": dict(use_gfam=True, use_glpe=False),
            "baseline+glpe": dict(use_gfam=False, use_glpe=True), "ours": dict(use_gfam=True, use_glpe=True)}


@torch.no_grad()
def measure(model, size, dev, runs, amp):
    x = torch.randn(1, 3, size, size, device=dev)
    with FlopCounterMode(display=False) as fc:
        model(x)
    flops = fc.get_total_flops() / 2          # multiply-accumulates, the usual "FLOPs" of re-ID papers
    ctx = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda")
    with ctx:
        for _ in range(10):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(runs):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    return flops, (time.perf_counter() - t) / runs * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="vehicleid")
    ap.add_argument("--num_classes", type=int, default=13164)
    ap.add_argument("--sizes", nargs="*", type=int, default=[224])
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--opts", nargs="*", default=[])
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = get_config(a.dataset, a.opts)
    print(f"device: {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'} | backbone {cfg['backbone']} | "
          f"{a.num_classes} classes | amp {cfg['amp']}")
    print(f"{'variant':<18} {'size':>5} {'params':>10} {'FLOPs':>10} {'ms/img':>8}")
    for v in a.variants:
        model = build_model({**cfg, **VARIANTS[v]}, a.num_classes, pretrained=False).to(dev).eval()
        params = sum(p.numel() for p in model.parameters()) / 1e6
        for s in a.sizes:
            fl, ms = measure(model, s, dev, a.runs, cfg["amp"] == "bf16")
            print(f"{v:<18} {s:>5} {params:>9.1f}M {fl / 1e9:>9.1f}G {ms:>8.1f}", flush=True)
        del model


if __name__ == "__main__":
    main()
