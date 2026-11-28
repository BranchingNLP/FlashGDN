"""
flashgdn_fla.py — usa il modulo GatedDeltaNet di fla così com'è (conv, norm, gate fusi in Triton), ma sostituisce
SOLO il nucleo chunk_gated_delta_rule con flashgdn.gdn_chunk. Basta importarlo prima di creare il modello.

  import flashgdn_fla      # da qui in poi fla.layers.GatedDeltaNet usa FlashGDN

fla 0.6 passa al nucleo i valori GREZZI e fa il resto nel suo kernel; qui si rifà lo stesso in PyTorch:
  use_gate_in_kernel:          g = −e^A_log · softplus(g + dt_bias)
  use_beta_sigmoid_in_kernel:  β = sigmoid(β)        allow_neg_eigval: β = 2β
  use_qk_l2norm_in_kernel:     q, k normalizzati L2
  state_v_first:               lo stato è [B, H, V, K] invece di [B, H, K, V]
"""
import os

import torch
import torch.nn.functional as F

import fla.layers.gated_deltanet as _m
from flashgdn import gdn_chunk

_orig = _m.chunk_gated_delta_rule


def _prep(q, k, v, g, beta, A_log, dt_bias, gate: bool, bsig: bool, neg: bool, l2: bool):
    """quello che fla fa dentro il suo kernel: con torch.compile diventa 1-2 kernel fusi.
    q, k, v restano nel loro tipo (FlashGDN legge bf16 direttamente); la normalizzazione si calcola in fp32."""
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
    global _prep_c
    if os.environ.get("FLASHGDN_COMPILE", "1") == "0":
        return _prep
    if _prep_c is None:
        _prep_c = torch.compile(_prep, dynamic=False)
    return _prep_c


def chunk_gated_delta_rule(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False,
                           use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
                           state_v_first=False, cu_seqlens=None, use_gate_in_kernel=False, A_log=None, dt_bias=None,
                           **kw):
    if cu_seqlens is not None or kw.get("cp_context") is not None:      # casi che FlashGDN non copre: fla originale
        return _orig(q, k, v, g, beta, scale=scale, initial_state=initial_state, output_final_state=output_final_state,
                     use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
                     allow_neg_eigval=allow_neg_eigval, state_v_first=state_v_first, cu_seqlens=cu_seqlens,
                     use_gate_in_kernel=use_gate_in_kernel, A_log=A_log, dt_bias=dt_bias, **kw)
    dt = v.dtype
    q, k, v, g, beta = _prep_fn()(q, k, v, g, beta, A_log, dt_bias, bool(use_gate_in_kernel),
                                  bool(use_beta_sigmoid_in_kernel), bool(allow_neg_eigval), bool(use_qk_l2norm_in_kernel))
    s0 = initial_state.transpose(-1, -2) if (initial_state is not None and state_v_first) else initial_state
    o, s = gdn_chunk(q, k, v, beta, g, scale=scale, initial_state=s0, output_final_state=output_final_state)
    if s is not None and state_v_first:
        s = s.transpose(-1, -2).contiguous()
    return o.to(dt), s


_m.chunk_gated_delta_rule = chunk_gated_delta_rule
print("⤷ FlashGDN al posto del nucleo di fla (chunk_gated_delta_rule)", flush=True)
