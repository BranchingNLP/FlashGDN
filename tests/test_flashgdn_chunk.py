#!/usr/bin/env python3
"""
test_flashgdn_chunk.py — forma a blocchi: output e gradienti contro il riferimento ricorrente, poi tempi.

  versione FUSA (K = 64, V multiplo di 32): kernel nostri anche per le parti parallele
  versione PyTorch + kernel di stato: tutti gli altri casi (o FLASHGDN_FUSED=0)

  python3 test_flashgdn_chunk.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import os
import time

import torch
import torch.nn.functional as F

import flashgdn.chunk as gch
from flashgdn import gdn_chunk, gdn_recurrent

torch.manual_seed(0)
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False          # il riferimento in fp32 vero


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


names = ["q", "k", "v", "beta", "g", "S0"]


def check(label, cfgs, tol):
    ok = True
    print(f"\n{label}")
    for B, T, H, K, V in cfgs:
        x = inputs(B, T, H, K, V)
        dO = torch.randn(B, T, H, V, device=dev)
        dS = torch.randn(B, H, K, V, device=dev)
        o_r, s_r = reference(*x[:5], K ** -0.5, x[5])
        gr = torch.autograd.grad((o_r * dO).sum() + (s_r * dS).sum(), x)
        o_c, s_c = gdn_chunk(*x[:5], initial_state=x[5], output_final_state=True)
        gc = torch.autograd.grad((o_c * dO).sum() + (s_c * dS).sum(), x)
        errs = [((a - b).abs().max() / (a.abs().max() + 1e-6)).item() for a, b in zip(gr, gc)]
        eo = ((o_r - o_c).abs().max() / o_r.abs().max()).item()
        es = ((s_r - s_c).abs().max() / s_r.abs().max()).item()
        nan = any(torch.isnan(t).any().item() for t in gc) or torch.isnan(o_c).any().item()
        good = not nan and max(errs + [eo, es]) < tol
        ok &= good
        print(f"  B={B} T={T:3d} H={H:2d} K={K:3d} V={V:3d} | o {eo:.0e} S {es:.0e} | " +
              "  ".join(f"d{n} {e:.0e}" for n, e in zip(names, errs)) + f"  {'✓' if good else '✗'}" +
              ("  (NaN!)" if nan else ""))
    return ok


fused_cfgs = [(2, 37, 3, 64, 32), (1, 150, 4, 64, 64), (1, 64, 2, 64, 96), (2, 200, 12, 64, 128)]
ok = True
os.environ["FLASHGDN_FUSED"] = "0"
ok &= check("PyTorch + kernel di stato", [(2, 37, 3, 3, 2), (1, 150, 4, 16, 40), (1, 130, 2, 32, 100),
                                          (2, 200, 12, 64, 128)], 1e-3)
os.environ["FLASHGDN_FUSED"] = "1"
gch.MODE = "fp32"
ok &= check("FUSA, fp32", fused_cfgs, 1e-3)
gch.MODE = "tf32"
ok &= check("FUSA, TF32 + intermedi bf16 (errori ~1e-2 attesi)", fused_cfgs, 3e-2)
gch.MODE = "bf16"
ok &= check("FUSA, tensor core bf16 + intermedi bf16 (come fla: errori ~1e-2 attesi)", fused_cfgs, 3e-2)

# input bf16: q, k, v letti in bf16 dai kernel; riferimento in fp32 sugli STESSI valori arrotondati a bf16
print("\nFUSA bf16, input bf16 (q, k, v, dO in bf16; errori ~1e-2 attesi)")
for B, T, H, K, V in [(2, 37, 3, 64, 32), (2, 200, 12, 64, 128)]:
    x = inputs(B, T, H, K, V)
    xb = [t.detach().bfloat16().requires_grad_() for t in x[:3]] + x[3:]
    dO = torch.randn(B, T, H, V, device=dev).bfloat16()
    dS = torch.randn(B, H, K, V, device=dev)
    o_r, s_r = reference(xb[0].float(), xb[1].float(), xb[2].float(), xb[3], xb[4], K ** -0.5, xb[5])
    gr = torch.autograd.grad((o_r * dO.float()).sum() + (s_r * dS).sum(), xb)
    o_c, s_c = gdn_chunk(*xb[:5], initial_state=xb[5], output_final_state=True)
    gc = torch.autograd.grad((o_c.float() * dO.float()).sum() + (s_c * dS).sum(), xb)
    errs = [((a.float() - b.float()).abs().max() / (a.float().abs().max() + 1e-6)).item() for a, b in zip(gr, gc)]
    eo = ((o_r - o_c.float()).abs().max() / o_r.abs().max()).item()
    good = o_c.dtype == torch.bfloat16 and gc[0].dtype == torch.bfloat16 and max(errs + [eo]) < 3e-2
    ok &= good
    print(f"  B={B} T={T:3d} H={H:2d} K={K:3d} V={V:3d} | o {eo:.0e} ({o_c.dtype}) | " +
          "  ".join(f"d{n} {e:.0e}" for n, e in zip(names, errs)) + f"  {'✓' if good else '✗'}")

# velocità: uno strato GDN di Grace (batch 4, 2048 token, 12 teste, K=64, V=128)
torch.backends.cuda.matmul.allow_tf32 = True
x = inputs(4, 2048, 12, 64, 128)
dO = torch.randn(4, 2048, 12, 128, device=dev)


def bench(fn, n=10):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(n): fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


def fwd(f):
    with torch.no_grad(): f(*x[:5])


def fwdbwd(f):
    o, _ = f(*x[:5])
    torch.autograd.grad(o, x[:5], dO)                 # dO passato direttamente: si misura solo il kernel


def row(name, f, pre=lambda: None):
    pre()
    print(f"{name:38s} {bench(lambda: fwd(f)):7.1f} ms {bench(lambda: fwdbwd(f)):7.1f} ms")


print(f"\n1 strato (4×2048 token, 12 teste)        forward    fwd+bwd")
def setf(fused, mode): os.environ["FLASHGDN_FUSED"] = fused; gch.MODE = mode
row("FlashGDN fusa, bf16", gdn_chunk, lambda: setf("1", "bf16"))
row("FlashGDN fusa, TF32", gdn_chunk, lambda: setf("1", "tf32"))
row("FlashGDN fusa, fp32", gdn_chunk, lambda: setf("1", "fp32"))
row("FlashGDN PyTorch + torch.compile", gdn_chunk, lambda: setf("0", "bf16"))
row("FlashGDN ricorrente", gdn_recurrent)
xf = x
x = [t.detach().bfloat16().requires_grad_() for t in xf[:3]] + xf[3:]
dO = dO.bfloat16()
row("FlashGDN fusa, bf16, input bf16", gdn_chunk, lambda: setf("1", "bf16"))
row("FlashGDN fusa, TF32, input bf16", gdn_chunk, lambda: setf("1", "tf32"))
try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    row("fla (Triton), input bf16", lambda q, k, v, beta, g: chunk_gated_delta_rule(q, k, v, g, beta, scale=64 ** -0.5))
    x = xf; dO = dO.float()
    row("fla (Triton), input fp32", lambda q, k, v, beta, g: chunk_gated_delta_rule(q, k, v, g, beta, scale=64 ** -0.5))
except Exception as e:
    print(f"(fla non disponibile per il confronto: {type(e).__name__})")

setf("1", "bf16")
x = [t.detach().bfloat16().requires_grad_() for t in xf[:3]] + xf[3:]   # profilo con input bf16, come in training
dO = dO.bfloat16()
try:
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(3): fwdbwd(gdn_chunk)
        torch.cuda.synchronize()
    print("\nfusa bf16, input bf16, dove va il tempo (3 iterazioni):")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=14))
except Exception as e:
    print(f"(profiler non disponibile: {e})")

print("✓ forma a blocchi FlashGDN funziona" if ok else "✗ qualcosa non torna")
