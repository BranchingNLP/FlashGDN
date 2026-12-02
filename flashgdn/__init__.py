"""
flashgdn — Gated DeltaNet in CUDA, scritto da zero. Forma ricorrente: forward (inferenza) e backward (training).

    from flashgdn import gdn_recurrent
    o, state = gdn_recurrent(q, k, v, beta, g, initial_state=None, output_final_state=True)
    o.sum().backward()          # funziona: i gradienti arrivano a q, k, v, beta, g (e allo stato iniziale)

  q, k: [B, T, H, K]  (già normalizzate L2, come nel modello)    v: [B, T, H, V]
  beta: [B, T, H] in (0, 1)    g: [B, T, H] log del decadimento (≤ 0)
  ritorna o: [B, T, H, V] (stesso dtype di v) e lo stato finale [B, H, K, V] in float32 (o None)

Se nessun input richiede gradienti si usa il kernel di sola inferenza (più leggero); altrimenti quello di training,
che salva lo stato ogni 64 token e nel backward ricalcola il resto.
La prima importazione compila il codice CUDA (~1-2 minuti); poi resta in cache.
"""
import os

import torch

_ext = None


def _load():
    global _ext
    if _ext is None:
        import glob
        import hashlib
        from torch.utils.cpp_extension import load
        here = os.path.dirname(os.path.abspath(__file__))
        # torch ricompila solo se cambia flashgdn_ext.cu, non gli header inclusi: il nome contiene l'hash di TUTTI
        # i sorgenti, così ogni modifica a un .cuh produce un'estensione nuova
        h = hashlib.sha1()
        for f in sorted(glob.glob(os.path.join(here, "*.cu")) + glob.glob(os.path.join(here, "*.cuh"))):
            h.update(open(f, "rb").read())
        _ext = load(name=f"flashgdn_ext_{h.hexdigest()[:10]}", sources=[os.path.join(here, "flashgdn_ext.cu")],
                    extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)
    return _ext


class _GDNRecurrent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, beta, g, s0, scale):
        o, s_out, ckpt = _load().recurrent_fwd_train(q, k, v, beta, g, s0, scale)
        ctx.save_for_backward(q, k, v, beta, g, ckpt)
        ctx.scale, ctx.has_s0 = scale, s0 is not None
        return o, s_out

    @staticmethod
    def backward(ctx, do, ds_out):
        q, k, v, beta, g, ckpt = ctx.saved_tensors
        dq, dk, dv, dbeta, dg, ds0 = _load().recurrent_bwd(
            q, k, v, beta, g, ckpt, do.float().contiguous(),
            None if ds_out is None else ds_out.float().contiguous(), ctx.scale)
        return dq, dk, dv, dbeta, dg, (ds0 if ctx.has_s0 else None), None


def gdn_recurrent(q, k, v, beta, g, scale=None, initial_state=None, output_final_state=False):
    dtype = v.dtype
    f = lambda x: x.float().contiguous()
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    s0 = f(initial_state) if initial_state is not None else None
    ins = [q, k, v, beta, g] + ([initial_state] if initial_state is not None else [])
    if torch.is_grad_enabled() and any(x.requires_grad for x in ins):
        o, s = _GDNRecurrent.apply(f(q), f(k), f(v), f(beta), f(g), s0, scale)
    else:
        o, s = _load().recurrent_fwd(f(q), f(k), f(v), f(beta), f(g), s0, scale, bool(output_final_state))
    return o.to(dtype), (s if output_final_state else None)


from .chunk import gdn_chunk  # noqa: E402  forma a blocchi (training veloce)
from .fla_compat import chunk_gated_delta_rule, patch_fla, unpatch_fla  # noqa: E402  interfaccia di fla
from . import nn  # noqa: E402  strato completo senza fla
