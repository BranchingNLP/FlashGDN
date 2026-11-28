#!/usr/bin/env python3
"""
compare_gdn.py — uno strato GDN di Grace (d=1024, 12 teste, K=64, V=128), stessi pesi e stesso input:
gdn_torch vs FlashGDN. Confronta output e gradienti di TUTTI i parametri dello strato, poi i tempi fwd+bwd in bf16.

  cd /mnt/storage/Grace-TPU && python3 compare_gdn.py
"""
import os
import time

import torch

from gdn_torch import GatedDeltaNetTorch

torch.manual_seed(0)
dev = "cuda"
layer = GatedDeltaNetTorch(1024, 12, 64, expand_v=2).to(dev)
B, T = 4, 2048
x = torch.randn(B, T, 1024, device=dev) * 0.5


def run(impl, x):
    os.environ["GDN_IMPL"] = impl
    layer.zero_grad(set_to_none=True)
    xx = x.detach().clone().requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y, _, _ = layer(xx)
    (y.float() ** 2).mean().backward()
    return y.float().detach(), xx.grad.detach().clone(), {n: p.grad.detach().clone() for n, p in layer.named_parameters()}


y_t, gx_t, gp_t = run("torch", x)
y_c, gx_c, gp_c = run("flashgdn", x)
rel = lambda a, b: ((a - b).abs().max() / (b.abs().max() + 1e-12)).item()
print(f"output       {rel(y_c, y_t):.1e}")
print(f"grad input   {rel(gx_c, gx_t):.1e}")
worst = 0.0
for n in gp_t:
    e = rel(gp_c[n], gp_t[n]); worst = max(worst, e)
    print(f"grad {n:22s} {e:.1e}")
print("✓ FlashGDN dà gli stessi risultati di gdn_torch" if worst < 5e-2 and rel(y_c, y_t) < 5e-2 else "✗ differenze troppo grandi")


def bench(impl, n=10):
    for _ in range(3): run(impl, x)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(n): run(impl, x)
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


print(f"\nstrato GDN completo (proiezioni + conv + norm), {B}×{T} token, bf16, fwd+bwd:")
for impl in ["torch", "flashgdn"]:
    print(f"  {impl:6s} {bench(impl):7.1f} ms")
