"""
chunk.py — Gated DeltaNet in forma A BLOCCHI (per il training veloce): PyTorch + un kernel CUDA nostro.

  - le parti parallele (dentro ogni blocco di 64 token: γ, L, A, T = (I − A)⁻¹, u, w, attn, output)
    sono moltiplicazioni tra matrici su tutti i blocchi insieme (_prep e _post);
  - il passaggio di stato da un blocco al successivo (l'unica parte in sequenza) è il kernel statepass,
    con il suo backward. L'autograd di PyTorch fa il resto.

_prep e _post passano da torch.compile (le decine di piccole operazioni elemento per elemento diventano
pochi kernel fusi). FLASHGDN_COMPILE=0 per disattivarlo (es. per fare debug).
Con K = 64 e V multiplo di 32 (Grace) si usa la versione FUSA (flashgdn_fused.cuh): anche le parti parallele
sono kernel nostri, con i tensor core (MODE = "bf16" | "tf32" | "fp32"). FLASHGDN_FUSED=0 per disattivarla.
Limiti del kernel di stato: K ≤ 64.
"""
import os

import torch
import torch.nn.functional as F

C = 64
_TI = (torch.float32, torch.bfloat16, torch.float16)
MODE = "bf16"        # kernel fusi: "bf16" tensor core bf16 (come fla) | "tf32" tensor core TF32 | "fp32" esatto, per i controlli
_MODES = {"fp32": 0, "tf32": 1, "bf16": 2}



def _al(x):
    """I kernel leggono 16 byte alla volta: serve un indirizzo allineato (una vista con offset si copia)."""
    return x if x.data_ptr() % 16 == 0 else x.clone()

class _StatePass(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, w, kd, last, s0):
        from . import _load
        vnew, sst, sfin = _load().statepass_forward(u, w, kd, last, s0)
        ctx.save_for_backward(w, kd, last, vnew, sst)
        ctx.has_s0 = s0 is not None
        return vnew, sst, sfin

    @staticmethod
    def backward(ctx, dvnew, dsst, dsfin):
        from . import _load
        w, kd, last, vnew, sst = ctx.saved_tensors
        f = lambda x: None if x is None else x.float().contiguous()
        dvnew = torch.zeros_like(vnew) if dvnew is None else f(dvnew)
        dvt, dsnext, ds0 = _load().statepass_backward(w, kd, last, dvnew, f(dsst), f(dsfin))
        #   v_new = u − w·S          → du = dvt,  dw = −dvt · Sᵀ
        #   S' = last·S + kdᵀ·v_new  → dkd = v_new · dS'ᵀ,  dlast = Σ dS' ⊙ S
        du = dvt
        dw = -(dvt @ sst.transpose(-1, -2))
        dkd = vnew @ dsnext.transpose(-1, -2)
        dlast = (dsnext * sst).sum((-1, -2))
        return du, dw, dkd, dlast, (ds0 if ctx.has_s0 else None)


class _Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, beta, g, s0, scale, mode, sid=None, nseq=1):
        from . import _load
        o, sfin, Tm, gcs, attn, sst, vnew, w, kd, last = _load().fused_forward(q, k, v, beta, g, s0, scale, mode,
                                                                                sid, nseq)
        ctx.save_for_backward(q, k, v, beta, Tm, gcs, attn, sst, vnew, w, kd, last)
        ctx.scale, ctx.mode, ctx.has_s0, ctx.sid, ctx.nseq = scale, mode, s0 is not None, sid, nseq
        return o, sfin

    @staticmethod
    def backward(ctx, dO, dsfin):
        from . import _load
        saved = ctx.saved_tensors
        f = lambda x: None if x is None else x.float().contiguous()
        dO = torch.zeros_like(saved[2]) if dO is None else _al(dO.to(saved[0].dtype).contiguous())
        dq, dk, dv, db, dg, ds0 = _load().fused_backward(*saved, dO, f(dsfin), ctx.scale, ctx.mode, ctx.sid, ctx.nseq)
        return dq, dk, dv, db, dg, (ds0 if ctx.has_s0 else None), None, None, None, None


# ── sequenze impacchettate (cu_seqlens) ──────────────────────────────────────────────────────────
# Ogni sequenza viene spostata in modo che inizi su un confine di blocco da 64 token; i buchi sono token neutri
# (q = k = v = 0, β = 0, g = 0: non toccano lo stato). Nessun blocco contiene due sequenze, quindi i kernel dentro
# il blocco non cambiano: solo il passaggio di stato riparte da capo a ogni sequenza (sid = sequenza di ogni blocco).
_layout_cache = {}


def _seqlens(cu_seqlens):
    cu = cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else list(cu_seqlens)
    return [int(x) for x in cu]


def _layout(cu, T, device):
    key = (tuple(cu), T, str(device))
    if key not in _layout_cache:
        if cu[0] != 0 or cu[-1] != T or any(b < a for a, b in zip(cu, cu[1:])):
            raise ValueError(f"cu_seqlens deve andare da 0 a T = {T} in ordine crescente")
        lens = torch.tensor([b - a for a, b in zip(cu, cu[1:])])
        nch = ((lens + C - 1) // C).clamp(min=1)                       # anche una sequenza vuota ha un blocco
        cstart = nch.cumsum(0) - nch
        tok = torch.arange(T) - torch.repeat_interleave(torch.tensor(cu[:-1]), lens)
        idx = tok + torch.repeat_interleave(cstart * C, lens)          # posizione di ogni token nel tensore allineato
        sid = torch.repeat_interleave(torch.arange(len(lens), dtype=torch.int32), nch)
        if len(_layout_cache) > 64:
            _layout_cache.clear()
        _layout_cache[key] = (idx.to(device), sid.to(device), int(nch.sum()), len(lens))
    return _layout_cache[key]


def _varlen_loop(fn, q, k, v, beta, g, cu, scale, initial_state, output_final_state):
    """Riferimento (e ripiego): una chiamata per sequenza. Stato iniziale/finale [n_seq, H, K, V]."""
    H, K, V = q.shape[2], q.shape[3], v.shape[3]
    outs, fins = [], []
    for i, (a, b) in enumerate(zip(cu, cu[1:])):
        s0 = None if initial_state is None else initial_state[i:i + 1]
        if b == a:
            fins.append(s0 if s0 is not None else q.new_zeros(1, H, K, V, dtype=torch.float32))
            continue
        o, s = fn(q[:, a:b], k[:, a:b], v[:, a:b], beta[:, a:b], g[:, a:b], scale=scale, initial_state=s0,
                  output_final_state=True)
        outs.append(o)
        fins.append(s.float())
    o = torch.cat(outs, 1) if outs else v.new_zeros(v.shape)
    return o, (torch.cat(fins, 0) if output_final_state else None)


def _prep(q, k, v, beta, g, scale: float):
    """[B,T,H,·] → tutto quello che serve al passaggio di stato e agli output, per blocchi [B·H, N, C, ·]."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    q, k, v, g, beta = (x.transpose(1, 2).float() for x in (q, k, v, g, beta))       # [B, H, T, ...]
    pad = (C - T % C) % C
    if pad:                                                                         # token finti: non cambiano niente
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        g, beta = F.pad(g, (0, pad)), F.pad(beta, (0, pad))
    N = q.shape[2] // C
    q, k, v = (x.reshape(B * H, N, C, -1) for x in (q, k, v))
    g, beta = g.reshape(B * H, N, C), beta.reshape(B * H, N, C)

    q = q * scale
    gc = g.cumsum(-1)                                                               # γ
    tril = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    diff = gc[..., :, None] - gc[..., None, :]
    L = torch.where(tril, diff, torch.full_like(diff, -float("inf"))).exp()         # e^(γi−γj) sotto la diagonale
    k_beta = k * beta[..., None]
    A = (-(k_beta @ k.transpose(-1, -2)) * L).masked_fill(~tril.tril(-1), 0.0)       # strettamente inferiore
    eye = torch.eye(C, device=q.device, dtype=q.dtype)
    Tm = torch.linalg.solve_triangular(eye - A, eye.expand_as(A), upper=False, unitriangular=True)
    eg = gc.exp()[..., None]
    u = Tm @ (v * beta[..., None])
    w = Tm @ (k_beta * eg)
    attn = (q @ k.transpose(-1, -2)) * L
    q_dec = q * eg
    k_dec = k * (gc[..., -1:] - gc).exp()[..., None]
    last = gc[..., -1].exp()
    return u.contiguous(), w.contiguous(), k_dec.contiguous(), last.contiguous(), q_dec, attn


def _post(q_dec, sst, attn, vnew, B: int, T: int, H: int):
    o = q_dec @ sst + attn @ vnew                                                   # [B·H, N, C, V]
    V = o.shape[-1]
    return o.reshape(B, H, -1, V)[:, :, :T].transpose(1, 2)


_compiled = {}


def _fn(name):
    f = {"prep": _prep, "post": _post}[name]
    if os.environ.get("FLASHGDN_COMPILE", "1") == "0":
        return f
    if name not in _compiled:
        try:
            _compiled[name] = torch.compile(f, dynamic=False)
        except Exception:
            _compiled[name] = f
    return _compiled[name]


def gdn_chunk(q, k, v, beta, g, scale=None, initial_state=None, output_final_state=False, cu_seqlens=None):
    """Stessa interfaccia di gdn_recurrent: q, k [B,T,H,K], v [B,T,H,V], beta, g [B,T,H].
    cu_seqlens: sequenze impacchettate in un'unica riga (B = 1), confini [0, l1, l1+l2, …, T] come in fla;
    allora initial_state e lo stato finale sono [n_seq, H, K, V]."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    dtype = v.dtype
    scale = K ** -0.5 if scale is None else float(scale)
    fused = K == 64 and V % 32 == 0 and os.environ.get("FLASHGDN_FUSED", "1") != "0"

    if cu_seqlens is not None:
        if B != 1:
            raise ValueError("cu_seqlens: le sequenze vanno impacchettate in una riga (B = 1)")
        cu = _seqlens(cu_seqlens)
        if not fused:
            return _varlen_loop(gdn_chunk, q, k, v, beta, g, cu, scale, initial_state, output_final_state)
        idx, sid, Nc, nseq = _layout(cu, T, q.device)
        ti = q.dtype if (q.dtype in _TI and k.dtype == q.dtype and v.dtype == q.dtype) else torch.float32
        pad = lambda x, dt: x.to(dt).new_zeros((1, Nc * C) + tuple(x.shape[2:])).index_copy(1, idx, x.to(dt))
        s0 = None if initial_state is None else initial_state.float().contiguous()
        mode = _MODES[MODE] if torch.cuda.get_device_capability(q.device)[0] >= 8 else 0
        o, sfin = _Fused.apply(pad(q, ti), pad(k, ti), pad(v, ti), pad(beta, torch.float32), pad(g, torch.float32),
                               s0, scale, mode, sid, nseq)
        return o.index_select(1, idx).to(dtype), (sfin if output_final_state else None)

    if fused:
        # q, k, v restano nel loro tipo (bf16/fp16 letti direttamente dai kernel, convertiti in memoria condivisa)
        ti = q.dtype if (q.dtype in _TI and k.dtype == q.dtype and v.dtype == q.dtype) else torch.float32
        t = lambda x: _al(x.to(ti).contiguous())
        f = lambda x: x.float().contiguous()
        s0 = None if initial_state is None else f(initial_state)
        mode = _MODES[MODE] if torch.cuda.get_device_capability(q.device)[0] >= 8 else 0   # tensor core solo da sm_80
        o, sfin = _Fused.apply(t(q), t(k), t(v), f(beta), f(g), s0, scale, mode)
        return o.to(dtype), (sfin if output_final_state else None)

    u, w, k_dec, last, q_dec, attn = _fn("prep")(q, k, v, beta, g, scale)
    s0 = None if initial_state is None else initial_state.float().reshape(B * H, K, V).contiguous()
    vnew, sst, sfin = _StatePass.apply(u, w, k_dec, last, s0)
    o = _fn("post")(q_dec, sst, attn, vnew, B, T, H)
    return o.to(dtype), (sfin.view(B, H, K, V) if output_final_state else None)
