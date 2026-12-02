#!/usr/bin/env python3
"""test_varlen.py — sequenze impacchettate (cu_seqlens): kernel fuso contro una sequenza alla volta.
  python3 tests/test_varlen.py"""
import time
import torch
import torch.nn.functional as F
import flashgdn.chunk as ch
from flashgdn import gdn_chunk
from flashgdn.chunk import _varlen_loop

torch.manual_seed(0)
dev = "cuda"
H, K, V = 12, 64, 128


def rel(a, b):
    return ((a.float() - b.float()).norm() / (b.float().norm() + 1e-12)).item()


def inputs(T, dt):
    q = F.normalize(torch.randn(1, T, H, K, device=dev), dim=-1).to(dt)
    k = F.normalize(torch.randn(1, T, H, K, device=dev), dim=-1).to(dt)
    v = torch.randn(1, T, H, V, device=dev).to(dt)
    beta = torch.rand(1, T, H, device=dev)
    g = -torch.rand(1, T, H, device=dev) * 0.2
    return [t.requires_grad_() for t in (q, k, v, beta, g)]


def check(cu, dt, mode, with_s0=True):
    ch.MODE = mode
    T, n = cu[-1], len(cu) - 1
    xa = inputs(T, dt)
    xb = [t.detach().clone().requires_grad_() for t in xa]
    s0a = torch.randn(n, H, K, V, device=dev, requires_grad=True) if with_s0 else None
    s0b = s0a.detach().clone().requires_grad_() if with_s0 else None
    oa, sa = gdn_chunk(*xa, initial_state=s0a, output_final_state=True, cu_seqlens=torch.tensor(cu))
    ob, sb = _varlen_loop(gdn_chunk, *xb, cu, None, s0b, True)
    do, ds = torch.randn_like(oa), torch.randn_like(sa)
    torch.autograd.backward([oa, sa], [do, ds])
    torch.autograd.backward([ob, sb], [do, ds])
    names = ["q", "k", "v", "β", "g"] + (["s0"] if with_s0 else [])
    grads = [(a.grad, b.grad) for a, b in zip(xa + ([s0a] if with_s0 else []), xb + ([s0b] if with_s0 else []))]
    errs = [rel(oa, ob), rel(sa, sb)] + [rel(a, b) for a, b in grads]
    worst = max(errs)
    tag = "ok " if worst < (2e-2 if mode != "fp32" else 1e-4) else "ERR"
    print(f"{tag} {mode:4s} {str(dt)[6:]:8s} cu={cu if len(cu) < 8 else str(cu[:4])[:-1] + ', …]'}  "
          f"o {errs[0]:.1e}  S {errs[1]:.1e}  " + "  ".join(f"d{nm} {e:.1e}" for nm, e in zip(names, errs[2:])))


cases = [[0, 100], [0, 64, 128], [0, 5, 5, 130, 192, 200], [0, 1, 2, 3, 300, 301, 1000]]
for cu in cases:
    for dt, mode in ((torch.float32, "fp32"), (torch.bfloat16, "bf16")):
        check(cu, dt, mode)
check([0, 37, 500, 2048], torch.bfloat16, "bf16", with_s0=False)

# velocità: 8192 token in sequenze di lunghezza casuale, impacchettate vs una alla volta
ch.MODE = "bf16"
lens = torch.randint(50, 2048, (16,))
lens = lens[lens.cumsum(0) <= 8192]
cu = [0] + lens.cumsum(0).tolist()
x = inputs(cu[-1], torch.bfloat16)


def run(f):
    for _ in range(3):
        o, _ = f()
        o.sum().backward()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(10):
        o, _ = f()
        o.sum().backward()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / 10 * 1e3


tp = run(lambda: gdn_chunk(*x, cu_seqlens=torch.tensor(cu)))
tl = run(lambda: _varlen_loop(gdn_chunk, *x, cu, None, None, False))
print(f"{len(cu) - 1} sequenze, {cu[-1]} token, fwd+bwd: impacchettate {tp:.2f} ms | una alla volta {tl:.2f} ms")
