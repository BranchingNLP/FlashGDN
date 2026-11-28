#!/usr/bin/env python3
"""
diag_fla.py — un modulo GatedDeltaNet di fla, stessi pesi e stesso input: nucleo fla vs nucleo FlashGDN (via flashgdn_fla).
Controlla NaN, confronta output e gradienti di tutti i parametri, poi i tempi fwd+bwd del modulo.

  cd /mnt/storage/Grace-TPU && python3 diag_fla.py
"""
import time

import torch

import fla.layers
import fla.layers.gated_deltanet as m

orig = m.chunk_gated_delta_rule
import flashgdn_fla                                     # noqa: E402  (sostituisce il nucleo)
import flashgdn.chunk as gch                            # noqa: E402

torch.manual_seed(0)
dev = "cuda"
layer = fla.layers.GatedDeltaNet(hidden_size=512, num_heads=8, head_dim=64, expand_v=2, mode="chunk",
                                 use_gate=True, use_short_conv=True, conv_size=4, layer_idx=0).to(dev)
x = torch.randn(2, 2048, 512, device=dev)


def run(core):
    m.chunk_gated_delta_rule = core
    layer.zero_grad(set_to_none=True)
    xx = x.detach().clone().requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = layer(xx)[0]
    (y.float() ** 2).mean().backward()
    g = {n: (p.grad.detach().clone() if p.grad is not None else None) for n, p in layer.named_parameters()}
    return y.float().detach(), xx.grad.detach().clone(), g


rel = lambda a, b: ((a - b).abs().max() / (b.abs().max() + 1e-12)).item()
y0, gx0, gp0 = run(orig)
ok = True
for label, mode in [("FlashGDN bf16", "bf16"), ("FlashGDN TF32", "tf32"), ("FlashGDN fp32", "fp32")]:
    gch.MODE = mode
    y1, gx1, gp1 = run(flashgdn_fla.chunk_gated_delta_rule)
    none = [n for n in gp1 if gp1[n] is None and gp0[n] is not None]
    bad = [n for n in gp1 if gp1[n] is not None and not torch.isfinite(gp1[n]).all()]
    print(f"\n{label}: output {rel(y1, y0):.1e} | grad input {rel(gx1, gx0):.1e} | None: {none or '-'} | non finiti: {bad or '-'}")
    for n in gp0:
        if gp0[n] is not None and gp1[n] is not None:
            print(f"   grad {n:24s} {rel(gp1[n], gp0[n]):.1e}")
    ok &= not none and not bad and rel(y1, y0) < 5e-2
gch.MODE = "bf16"
print("\n✓ stesso modulo, stessi risultati" if ok else "\n✗ c'è ancora qualcosa che non torna")


def bench(core, n=10):
    for _ in range(3): run(core)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(n): run(core)
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


print(f"\nmodulo GatedDeltaNet di fla, 2×2048 token, bf16, fwd+bwd:")
print(f"  nucleo fla   {bench(orig):6.1f} ms")
print(f"  nucleo FlashGDN  {bench(flashgdn_fla.chunk_gated_delta_rule):6.1f} ms")
m.chunk_gated_delta_rule = flashgdn_fla.chunk_gated_delta_rule
