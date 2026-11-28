#!/usr/bin/env python3
"""
test_fla_compat.py — flashgdn.patch_fla(): un modulo GatedDeltaNet di fla, stessi pesi e stesso input,
con i kernel di fla e con quelli di FlashGDN. Confronta output e gradienti, poi i tempi. Richiede fla.

  python3 tests/test_fla_compat.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

import flashgdn  # noqa: E402

try:
    import fla.layers
except ImportError:
    sys.exit("questo test richiede fla:  pip install flash-linear-attention")

torch.manual_seed(0)
layer = fla.layers.GatedDeltaNet(hidden_size=512, num_heads=8, head_dim=64, expand_v=2, mode="chunk",
                                 use_gate=True, use_short_conv=True, conv_size=4, layer_idx=0).cuda()
x = torch.randn(2, 2048, 512, device="cuda")


def run():
    layer.zero_grad(set_to_none=True)
    xx = x.detach().clone().requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = layer(xx)[0]
    (y.float() ** 2).mean().backward()
    return y.float().detach(), xx.grad.detach().clone(), {n: p.grad.detach().clone() for n, p in layer.named_parameters()}


def bench(n=10):
    for _ in range(3): run()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(n): run()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


rel = lambda a, b: ((a - b).abs().max() / (b.abs().max() + 1e-12)).item()
y0, gx0, gp0 = run()
t_fla = bench()
flashgdn.patch_fla()
y1, gx1, gp1 = run()
t_fg = bench()
flashgdn.unpatch_fla()

worst = max((rel(gp1[n], gp0[n]), n) for n in gp0)
print(f"output {rel(y1, y0):.1e} | grad input {rel(gx1, gx0):.1e} | grad peggiore {worst[0]:.1e} ({worst[1]})")
print(f"modulo GatedDeltaNet di fla, 2×2048 token, bf16, fwd+bwd:  fla {t_fla:.1f} ms | FlashGDN {t_fg:.1f} ms")
ok = rel(y1, y0) < 5e-2 and worst[0] < 5e-2
print("✓ patch_fla funziona" if ok else "✗ differenze troppo grandi")
