#!/usr/bin/env python3
"""test_nn.py — flashgdn.nn.GatedDeltaNet contro fla.layers.GatedDeltaNet (stessi pesi) + cache di generazione.
  python3 tests/test_nn.py          (serve CUDA; il confronto con fla solo se fla è installato)"""
import time
import torch
from flashgdn.nn import GatedDeltaNet

torch.manual_seed(0)
dev = "cuda"
B, T, D, H, K = 4, 2048, 1024, 12, 64          # uno strato GDN di Grace
x = torch.randn(B, T, D, device=dev, dtype=torch.bfloat16)


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def bench(m, x, n=20):
    xx = x.detach().requires_grad_()
    for _ in range(3):
        m(xx)[0].sum().backward()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n):
        m(xx)[0].sum().backward()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


ours = GatedDeltaNet(hidden_size=D, num_heads=H, head_dim=K, expand_v=2).to(dev, torch.bfloat16)
try:
    from fla.layers import GatedDeltaNet as FlaGDN
    fla = FlaGDN(hidden_size=D, num_heads=H, head_dim=K, expand_v=2, mode="chunk", use_gate=True,
                 use_short_conv=True, conv_size=4).to(dev, torch.bfloat16)
    ours = GatedDeltaNet.from_fla(fla)
    xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
    ya, yb = fla(xa)[0], ours(xb)[0]
    dy = torch.randn_like(ya)
    ya.backward(dy); yb.backward(dy)
    print(f"output     rel. err vs fla: {rel(yb, ya):.2e}")
    print(f"dx         rel. err vs fla: {rel(xb.grad, xa.grad):.2e}")
    for n in ("q_proj.weight", "A_log", "dt_bias", "q_conv1d.weight", "o_norm.weight"):
        pa, pb = dict(fla.named_parameters())[n].grad, dict(ours.named_parameters())[n].grad
        print(f"d{n:16s} rel. err vs fla: {rel(pb, pa):.2e}")
    print(f"strato intero fwd+bwd: fla {bench(fla, x):.2f} ms | FlashGDN {bench(ours, x):.2f} ms")
except ImportError:
    print("fla non installato: salto il confronto")

# cache: prefill + un token alla volta == forward intero
with torch.no_grad():
    xs = x[:1, :96].float(); m = ours.float()
    full = m(xs)[0]
    y, _, st = m(xs[:, :64], use_cache=True)
    ys = [y]
    for t in range(64, 96):
        y, _, st = m(xs[:, t:t + 1], state=st, use_cache=True)
        ys.append(y)
    print(f"cache vs forward intero: {rel(torch.cat(ys, 1), full):.2e}")
