"""
fla_compat.py — FlashGDN con la stessa interfaccia di flash-linear-attention (fla).

  import flashgdn
  flashgdn.patch_fla()            # da qui in poi fla.layers.GatedDeltaNet usa i kernel FlashGDN
  ...
  flashgdn.unpatch_fla()          # torna ai kernel Triton di fla

oppure, senza fla installato, direttamente:

  from flashgdn import chunk_gated_delta_rule
  o, final_state = chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)

Stessi argomenti di fla.ops.gated_delta_rule.chunk_gated_delta_rule (fla ≥ 0.6). fla passa al suo kernel
valori grezzi e fa il resto dentro il kernel; qui lo stesso si fa in PyTorch prima dei kernel FlashGDN:
  use_gate_in_kernel:          g = −e^A_log · softplus(g + dt_bias)
  use_beta_sigmoid_in_kernel:  β = sigmoid(β)        allow_neg_eigval: β = 2β
  use_qk_l2norm_in_kernel:     q, k normalizzati L2 (in fp32)
  state_v_first:               lo stato è [B, H, V, K] invece di [B, H, K, V]
cu_seqlens (sequenze impacchettate) è supportato. I casi che FlashGDN non copre (context parallel, head_first, K > 64,
tensori su CPU) passano al kernel originale di fla, se fla è installato.
"""
import os

import torch
import torch.nn.functional as F

from .chunk import gdn_chunk

_fla_orig = None          # chunk_gated_delta_rule originale di fla (dopo patch_fla, o importato al volo)
_patched = []             # (modulo, nome, valore originale) per unpatch_fla


def _prep(q, k, v, g, beta, A_log, dt_bias, gate: bool, bsig: bool, neg: bool, l2: bool):
    g, beta = g.float(), beta.float()
    if gate:
        g = -A_log.float().exp() * F.softplus(g + (dt_bias.float() if dt_bias is not None else 0.0))
    if bsig:
        beta = beta.sigmoid()
    if neg:
        beta = beta * 2.0
    if l2:
        q = F.normalize(q.float(), dim=-1, eps=1e-6).to(q.dtype)
        k = F.normalize(k.float(), dim=-1, eps=1e-6).to(k.dtype)
    return q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(), beta.contiguous()


_prep_c = None


def _prep_fn():
    """torch.compile riunisce queste piccole operazioni in 1-2 kernel (FLASHGDN_COMPILE=0 per disattivarlo)."""
    global _prep_c
    if os.environ.get("FLASHGDN_COMPILE", "1") == "0":
        return _prep
    if _prep_c is None:
        try:
            _prep_c = torch.compile(_prep, dynamic=False)
        except Exception:
            _prep_c = _prep
    return _prep_c


def _original():
    if _fla_orig is not None:
        return _fla_orig
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as f
        return f
    except ImportError:
        return None


def chunk_gated_delta_rule(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False,
                           use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
                           state_v_first=False, cu_seqlens=None, use_gate_in_kernel=False, A_log=None, dt_bias=None,
                           **kw):
    """Come fla.ops.gated_delta_rule.chunk_gated_delta_rule; q, k [B,T,H,K], v [B,T,H,V], g, beta [B,T,H]."""
    unsupported = (kw.get("cp_context") is not None or kw.get("head_first", False)
                   or not q.is_cuda or q.shape[-1] > 64)
    if unsupported:
        orig = _original()
        if orig is None:
            raise NotImplementedError("FlashGDN: context parallel / head_first / K > 64 / CPU "
                                      "non supportati, e fla non è installato per ripiegare")
        return orig(q, k, v, g, beta, scale=scale, initial_state=initial_state, output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                    allow_neg_eigval=allow_neg_eigval, state_v_first=state_v_first, cu_seqlens=cu_seqlens,
                    use_gate_in_kernel=use_gate_in_kernel, A_log=A_log, dt_bias=dt_bias, **kw)
    dt = v.dtype
    q, k, v, g, beta = _prep_fn()(q, k, v, g, beta, A_log, dt_bias, bool(use_gate_in_kernel),
                                  bool(use_beta_sigmoid_in_kernel), bool(allow_neg_eigval),
                                  bool(use_qk_l2norm_in_kernel))
    s0 = initial_state.transpose(-1, -2) if (initial_state is not None and state_v_first) else initial_state
    o, s = gdn_chunk(q, k, v, beta, g, scale=scale, initial_state=s0, output_final_state=output_final_state,
                     cu_seqlens=cu_seqlens)
    if s is not None and state_v_first:
        s = s.transpose(-1, -2).contiguous()
    return o.to(dt), s


def patch_fla(verbose=True):
    """Fa usare FlashGDN a fla: sostituisce chunk_gated_delta_rule nei moduli di fla che lo usano.
    Va chiamata prima del forward (anche dopo aver creato il modello). Ritorna il numero di sostituzioni."""
    global _fla_orig
    if _patched:
        return len(_patched)
    import importlib
    import fla.ops.gated_delta_rule as ops
    _fla_orig = ops.chunk_gated_delta_rule
    for name in ("fla.ops.gated_delta_rule", "fla.layers.gated_deltanet", "fla.layers"):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        if getattr(mod, "chunk_gated_delta_rule", None) is _fla_orig:
            _patched.append((mod, "chunk_gated_delta_rule", _fla_orig))
            setattr(mod, "chunk_gated_delta_rule", chunk_gated_delta_rule)
    if verbose:
        print(f"⤷ FlashGDN al posto di fla.chunk_gated_delta_rule ({len(_patched)} moduli)", flush=True)
    return len(_patched)


def unpatch_fla():
    """Rimette i kernel originali di fla."""
    global _fla_orig
    while _patched:
        mod, name, val = _patched.pop()
        setattr(mod, name, val)
    _fla_orig = None
