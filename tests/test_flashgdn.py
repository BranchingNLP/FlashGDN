#!/usr/bin/env python3
"""
test_flashgdn.py — controlla che il kernel CUDA di FlashGDN dia gli stessi risultati di un riferimento in PyTorch,
poi misura la velocità di un passo di generazione con le dimensioni di Grace.

  python3 test_flashgdn.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import time

import torch
import torch.nn.functional as F

from flashgdn import gdn_recurrent

torch.manual_seed(0)
dev = "cuda"


def reference(q, k, v, beta, g, scale, s0=None):
    """Stessa regola di flashgdn.c, scritta con PyTorch (lenta ma ovviamente giusta)."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    S = torch.zeros(B, H, K, V, device=q.device) if s0 is None else s0.clone()
    out = []
    for t in range(T):
        qt, kt, vt = q[:, t], k[:, t], v[:, t]                       # [B, H, K/V]
        S = S * g[:, t].exp()[..., None, None]
        pred = torch.einsum("bhk,bhkv->bhv", kt, S)
        err = beta[:, t][..., None] * (vt - pred)
        S = S + kt[..., :, None] * err[..., None, :]
        out.append(scale * torch.einsum("bhk,bhkv->bhv", qt, S))
    return torch.stack(out, 1), S


def make(B, T, H, K, V):
    q = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
    k = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
    v = torch.randn(B, T, H, V, device=dev)
    beta = torch.rand(B, T, H, device=dev).sigmoid()
    g = -F.softplus(torch.randn(B, T, H, device=dev)) * 0.5
    return q, k, v, beta, g


ok = True
for B, T, H, K, V in [(2, 37, 3, 3, 2), (1, 100, 4, 16, 40), (2, 256, 12, 64, 128), (1, 64, 2, 128, 256)]:
    q, k, v, beta, g = make(B, T, H, K, V)
    scale = K ** -0.5
    s0 = torch.randn(B, H, K, V, device=dev) * 0.1
    o_ref, s_ref = reference(q, k, v, beta, g, scale, s0)
    o, s = gdn_recurrent(q, k, v, beta, g, initial_state=s0, output_final_state=True)
    d_o, d_s = (o - o_ref).abs().max().item(), (s - s_ref).abs().max().item()

    # generazione token per token passando lo stato: deve dare lo stesso risultato della sequenza intera
    st, outs = s0, []
    for t in range(T):
        ot, st = gdn_recurrent(q[:, t:t + 1], k[:, t:t + 1], v[:, t:t + 1], beta[:, t:t + 1], g[:, t:t + 1],
                               initial_state=st, output_final_state=True)
        outs.append(ot)
    d_step = (torch.cat(outs, 1) - o).abs().max().item()

    good = max(d_o, d_s, d_step) < 1e-4
    ok &= good
    print(f"B={B} T={T:3d} H={H:2d} K={K:3d} V={V:3d} | Δoutput {d_o:.1e}  Δstato {d_s:.1e}  "
          f"Δtoken-per-token {d_step:.1e}  {'✓' if good else '✗'}")

# velocità: un passo di generazione con le dimensioni di uno strato GDN di Grace (12 teste, K=64, V=128)
q, k, v, beta, g = make(1, 1, 12, 64, 128)
st = torch.zeros(1, 12, 64, 128, device=dev)
for _ in range(10):
    gdn_recurrent(q, k, v, beta, g, initial_state=st, output_final_state=True)
torch.cuda.synchronize()
t0, n = time.time(), 2000
for _ in range(n):
    _, st = gdn_recurrent(q, k, v, beta, g, initial_state=st, output_final_state=True)
torch.cuda.synchronize()
print(f"\npasso di generazione (1 strato, 12 teste): {(time.time() - t0) / n * 1e6:.1f} µs")
print("✓ FlashGDN CUDA funziona" if ok else "✗ qualcosa non torna")
