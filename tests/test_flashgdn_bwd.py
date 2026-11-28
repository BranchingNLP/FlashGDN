#!/usr/bin/env python3
"""
test_flashgdn_bwd.py — i gradienti del kernel CUDA devono coincidere con quelli dell'autograd di PyTorch
sul riferimento ricorrente; poi misura forward+backward con le dimensioni di uno strato di Grace.

  python3 test_flashgdn_bwd.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import time

import torch
import torch.nn.functional as F

from flashgdn import gdn_recurrent

torch.manual_seed(0)
dev = "cuda"


def reference(q, k, v, beta, g, scale, s0):
    B, T, H, K = q.shape
    S = s0
    out = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        pred = torch.einsum("bhk,bhkv->bhv", k[:, t], S)
        err = beta[:, t][..., None] * (v[:, t] - pred)
        S = S + k[:, t][..., :, None] * err[..., None, :]
        out.append(scale * torch.einsum("bhk,bhkv->bhv", q[:, t], S))
    return torch.stack(out, 1), S


def inputs(B, T, H, K, V):
    q = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
    k = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
    v = torch.randn(B, T, H, V, device=dev)
    beta = torch.rand(B, T, H, device=dev).sigmoid()
    g = -F.softplus(torch.randn(B, T, H, device=dev)) * 0.5
    s0 = torch.randn(B, H, K, V, device=dev) * 0.1
    return [x.requires_grad_() for x in (q, k, v, beta, g, s0)]


ok = True
names = ["q", "k", "v", "beta", "g", "S0"]
# include T non multiplo di 64 (ultimo blocco corto), V > 128 (più blocchi CUDA per testa), K piccolo
for B, T, H, K, V in [(2, 37, 3, 3, 2), (1, 150, 4, 16, 40), (2, 200, 12, 64, 128), (1, 130, 2, 128, 256)]:
    x = inputs(B, T, H, K, V)
    dO = torch.randn(B, T, H, V, device=dev)
    dS = torch.randn(B, H, K, V, device=dev)                           # gradiente anche sullo stato finale

    o_r, s_r = reference(*x[:5], K ** -0.5, x[5])
    gr = torch.autograd.grad((o_r * dO).sum() + (s_r * dS).sum(), x)
    o_c, s_c = gdn_recurrent(*x[:5], initial_state=x[5], output_final_state=True)
    gc = torch.autograd.grad((o_c * dO).sum() + (s_c * dS).sum(), x)

    errs = [((a - b).abs().max() / (a.abs().max() + 1e-6)).item() for a, b in zip(gr, gc)]
    good = max(errs) < 1e-3 and (o_r - o_c).abs().max().item() < 1e-4
    ok &= good
    print(f"B={B} T={T:3d} H={H:2d} K={K:3d} V={V:3d} | " +
          "  ".join(f"d{n} {e:.0e}" for n, e in zip(names, errs)) + f"  {'✓' if good else '✗'}")

# velocità: forward+backward di uno strato GDN di Grace (batch 4, 2048 token, 12 teste, K=64, V=128)
x = inputs(4, 2048, 12, 64, 128)
dO = torch.randn(4, 2048, 12, 128, device=dev)
for _ in range(2):
    o, _ = gdn_recurrent(*x[:5])
    torch.autograd.grad((o * dO).sum(), x[:5])
torch.cuda.synchronize()
t0 = time.time()
for _ in range(5):
    o, _ = gdn_recurrent(*x[:5])
    torch.autograd.grad((o * dO).sum(), x[:5])
torch.cuda.synchronize()
ms = (time.time() - t0) / 5 * 1000
print(f"\nforward+backward, 1 strato (4×2048 token, 12 teste): {ms:.1f} ms")
try:                                                                    # confronto con fla, se c'è
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    xs = [t.detach().clone().requires_grad_() for t in x[:5]]
    def fla_step():
        o, _ = chunk_gated_delta_rule(xs[0], xs[1], xs[2], xs[4], xs[3], scale=64 ** -0.5)
        torch.autograd.grad((o * dO).sum(), xs)
    for _ in range(2): fla_step()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(5): fla_step()
    torch.cuda.synchronize()
    print(f"stessa cosa con fla (forma a blocchi, Triton):    {(time.time() - t0) / 5 * 1000:.1f} ms")
except Exception as e:
    print(f"(fla non disponibile per il confronto: {type(e).__name__})")
print("✓ backward FlashGDN CUDA funziona" if ok else "✗ qualcosa non torna")
