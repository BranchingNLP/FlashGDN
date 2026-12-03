"""
flashgdn.nn — lo strato Gated DeltaNet completo, senza fla.

    from flashgdn.nn import GatedDeltaNet
    layer = GatedDeltaNet(hidden_size=1024, num_heads=12, head_dim=64, expand_v=2).cuda()
    y, _, _ = layer(x)                                   # x [B, T, hidden]  → y [B, T, hidden]

    # generazione token per token con cache (stato S + coda delle convoluzioni corte)
    y, _, st = layer(prompt, use_cache=True)
    y, _, st = layer(next_tok, state=st, use_cache=True)

Stessi nomi dei parametri di fla.layers.GatedDeltaNet (q/k/v/a/b/g/o_proj, A_log, dt_bias, q/k/v_conv1d, o_norm):
un checkpoint addestrato con fla si carica con load_state_dict, e GatedDeltaNet.from_fla(m) converte uno strato.
replace_fla(model) sostituisce in place tutti gli strati GDN di fla dentro un modello.

Kernel: forma a blocchi (gdn_chunk) per prompt e training, forma ricorrente (gdn_recurrent) per T = 1 e per K > 64.
Su CPU usa un riferimento in PyTorch (lento, ma esatto: utile per test e debug).
Sequenze impacchettate: layer(x, cu_seqlens=cu) con x [1, T, hidden] (training senza padding).
Non coperto (per ora): num_v_heads ≠ num_heads (GVA), maschere di padding.
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- pezzi dello strato

def _conv_silu(x, w, b, pre, pos=None):
    """Convoluzione causale depthwise come somma di W prodotti sfasati (si fonde bene con torch.compile,
    al contrario della conv1d depthwise di cuDNN, lenta nel backward). x [B,T,D], w [D,1,W], pre [B,W−1,D].
    pos [T] (sequenze impacchettate): posizione di ogni token nella sua sequenza; un token non vede quelli
    della sequenza precedente."""
    T, W = x.shape[1], w.shape[-1]
    full = F.pad(x, (0, 0, W - 1, 0)) if pre is None else torch.cat([pre.to(x.dtype), x], 1)
    w = w[:, 0].to(x.dtype)
    y = full[:, W - 1:W - 1 + T] * w[:, W - 1]
    for i in range(W - 1):
        term = full[:, i:i + T] * w[:, i]                              # token di d = W−1−i posizioni prima
        if pos is not None:
            term = term * (pos >= W - 1 - i).to(x.dtype)[None, :, None]
        y = y + term
    if b is not None:
        y = y + b.to(x.dtype)
    return F.silu(y), full[:, T:]


class ShortConvolution(nn.Conv1d):
    """Convoluzione causale per canale (depthwise) + SiLU. Pesi [D, 1, K] come fla.
    cache: gli ultimi K−1 input [B, K−1, D], per continuare la sequenza un token alla volta."""

    def __init__(self, dim, kernel_size=4, bias=False):
        super().__init__(dim, dim, kernel_size, groups=dim, padding=kernel_size - 1, bias=bias)

    def forward(self, x, cache=None, pos=None):
        return _conv_silu(x, self.weight, self.bias, cache, pos)


class RMSNormGated(nn.Module):
    """RMSNorm sull'ultima dimensione, poi · SiLU(gate) (gate=None: RMSNorm semplice). Calcolo in fp32."""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps

    def forward(self, x, gate=None):
        dt = x.dtype
        x = x.float()
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()
        if gate is not None:
            y = y * F.silu(gate.float())
        return y.to(dt)


def _l2norm(x, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).sum(-1, keepdim=True) + eps)).to(x.dtype)


def _recurrent_ref(q, k, v, beta, g, scale, S=None):
    """Riferimento PyTorch (CPU): S ← αS;  S ← S + β k (v − Sᵀk)ᵀ;  o = scale · Sᵀq."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    q, k, v, beta, g = (x.float() for x in (q, k, v, beta, g))
    S = q.new_zeros(B, H, K, V) if S is None else S.float().clone()
    out = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        kt = k[:, t]
        err = v[:, t] - torch.einsum("bhk,bhkv->bhv", kt, S)
        S = S + beta[:, t][..., None, None] * kt[..., :, None] * err[..., None, :]
        out.append(scale * torch.einsum("bhk,bhkv->bhv", q[:, t], S))
    return torch.stack(out, 1), S


def gdn_auto(q, k, v, beta, g, scale=None, initial_state=None, output_final_state=False, cu_seqlens=None):
    """Sceglie il kernel: chunk per sequenze, ricorrente per un token o K > 64, riferimento su CPU.
    cu_seqlens: sequenze impacchettate (B = 1); stati [n_seq, H, K, V]."""
    K = q.shape[-1]
    scale = K ** -0.5 if scale is None else float(scale)
    if cu_seqlens is not None:
        from .chunk import _seqlens, _varlen_loop, gdn_chunk
        if q.is_cuda and K <= 64:
            return gdn_chunk(q, k, v, beta, g, scale=scale, initial_state=initial_state,
                             output_final_state=output_final_state, cu_seqlens=cu_seqlens)
        return _varlen_loop(gdn_auto, q, k, v, beta, g, _seqlens(cu_seqlens), scale, initial_state,
                            output_final_state)
    if not q.is_cuda:
        o, S = _recurrent_ref(q, k, v, beta, g, scale, initial_state)
        return o.to(v.dtype), (S if output_final_state else None)
    if q.shape[1] == 1 or K > 64:
        from . import gdn_recurrent
        return gdn_recurrent(q, k, v, beta, g, scale=scale, initial_state=initial_state,
                             output_final_state=output_final_state)
    from .chunk import gdn_chunk
    return gdn_chunk(q, k, v, beta, g, scale=scale, initial_state=initial_state,
                     output_final_state=output_final_state)



def _pre(q, k, v, b, a, A_log, dt_bias, conv, caches, pos, H: int, Kd: int, Vd: int, neg: bool):
    """proiezioni → conv corta + SiLU, L2 di q/k, β, g (tutto ciò che fla fa dentro i suoi kernel)."""
    B, T = q.shape[:2]
    if conv is None:
        q, k, v, caches = F.silu(q), F.silu(k), F.silu(v), (None, None, None)
    else:
        (q, cq), (k, ck), (v, cv) = (_conv_silu(t, w, bb, c, pos) for t, (w, bb), c in zip((q, k, v), conv, caches))
        caches = (cq, ck, cv)
    q, k = _l2norm(q.view(B, T, H, Kd)), _l2norm(k.view(B, T, H, Kd))
    beta = b.float().sigmoid()
    if neg:
        beta = beta * 2.0
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    return q, k, v.view(B, T, H, Vd), beta, g, caches


def _post(o, gate, w, eps: float, dt: torch.dtype):
    """RMSNorm per testa · SiLU(gate), poi [B, T, H·V]."""
    B, T, H, Vd = o.shape
    of = o.float()
    y = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps) * w.float()
    if gate is not None:
        y = y * F.silu(gate.float().view(B, T, H, Vd))
    return y.to(dt).reshape(B, T, H * Vd)


def _positions(cu_seqlens, T, device):
    """posizione di ogni token dentro la sua sequenza: [0, 1, …, l1−1, 0, 1, …]"""
    from .chunk import _seqlens
    cu = _seqlens(cu_seqlens)
    lens = torch.tensor([b - a for a, b in zip(cu, cu[1:])])
    return (torch.arange(T) - torch.repeat_interleave(torch.tensor(cu[:-1]), lens)).to(device)


_compiled = {}


def _fn(name):
    """In training (gradienti attivi, CUDA) le funzioni passano da torch.compile; in generazione restano eager,
    così prompt di lunghezza diversa e token singoli non ricompilano. FLASHGDN_COMPILE=0 per disattivare."""
    f = {"pre": _pre, "post": _post}[name]
    if not torch.is_grad_enabled() or os.environ.get("FLASHGDN_COMPILE", "1") == "0":
        return f
    if name not in _compiled:
        try:
            _compiled[name] = torch.compile(f, dynamic=False)
        except Exception:
            _compiled[name] = f
    return _compiled[name]


# ---------------------------------------------------------------- lo strato

class GatedDeltaNet(nn.Module):
    def __init__(self, hidden_size=1024, num_heads=12, head_dim=64, expand_v=2.0, use_gate=True,
                 use_short_conv=True, conv_size=4, conv_bias=False, allow_neg_eigval=False, norm_eps=1e-5,
                 layer_idx=None, **_):
        super().__init__()
        self.hidden_size, self.num_heads, self.layer_idx = hidden_size, num_heads, layer_idx
        self.head_k_dim, self.head_v_dim = head_dim, int(head_dim * expand_v)
        self.key_dim, self.value_dim = num_heads * head_dim, num_heads * self.head_v_dim
        self.use_gate, self.use_short_conv, self.conv_size = use_gate, use_short_conv, conv_size
        self.allow_neg_eigval = allow_neg_eigval

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.a_proj = nn.Linear(hidden_size, num_heads, bias=False)          # → passo di decadimento
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)          # → β
        # stessa inizializzazione di fla (Mamba2): A ~ U(0, 16), dt ~ logU(1e-3, 1e-1)
        self.A_log = nn.Parameter(torch.empty(num_heads).uniform_(0, 16).log())
        self.A_log._no_weight_decay = True
        dt = torch.exp(torch.rand(num_heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))      # softplus⁻¹(dt)
        self.dt_bias._no_weight_decay = True
        if use_short_conv:
            self.q_conv1d = ShortConvolution(self.key_dim, conv_size, conv_bias)
            self.k_conv1d = ShortConvolution(self.key_dim, conv_size, conv_bias)
            self.v_conv1d = ShortConvolution(self.value_dim, conv_size, conv_bias)
        if use_gate:
            self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.o_norm = RMSNormGated(self.head_v_dim, norm_eps)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def forward(self, x, state=None, use_cache=False, cu_seqlens=None, **_):
        """x [B, T, hidden]. state: quello ritornato dalla chiamata precedente (o None).
        cu_seqlens: più sequenze impacchettate in x [1, T, hidden], confini [0, l1, l1+l2, …, T] (come fla);
        nessuna informazione passa da una sequenza all'altra. Non si combina con state/use_cache.
        Ritorna (y, None, nuovo_state) — stessa forma a 3 elementi di fla; nuovo_state è None se use_cache=False."""
        B, T, _ = x.shape
        H, Kd, Vd = self.num_heads, self.head_k_dim, self.head_v_dim
        pos = None
        if cu_seqlens is not None:
            if state is not None or use_cache:
                raise NotImplementedError("FlashGDN: cu_seqlens con state/use_cache non supportato")
            pos = _positions(cu_seqlens, T, x.device)
        st = state or {}
        conv = ([(m.weight, m.bias) for m in (self.q_conv1d, self.k_conv1d, self.v_conv1d)]
                if self.use_short_conv else None)
        q, k, v, beta, g, caches = _fn("pre")(self.q_proj(x), self.k_proj(x), self.v_proj(x), self.b_proj(x),
                                       self.a_proj(x), self.A_log, self.dt_bias, conv,
                                       (st.get("cq"), st.get("ck"), st.get("cv")), pos, H, Kd, Vd,
                                       self.allow_neg_eigval)
        o, S = gdn_auto(q, k, v, beta, g, initial_state=st.get("S"), output_final_state=use_cache,
                        cu_seqlens=cu_seqlens)
        gate = self.g_proj(x) if self.use_gate else None
        o = _fn("post")(o, gate, self.o_norm.weight, self.o_norm.eps, x.dtype)
        new = {"S": S, "cq": caches[0], "ck": caches[1], "cv": caches[2]} if use_cache else None
        return self.o_proj(o), None, new

    @classmethod
    def from_fla(cls, m):
        """Copia di uno strato fla.layers.GatedDeltaNet (stessi pesi, stesso device e dtype)."""
        if getattr(m, "num_v_heads", m.num_heads) != m.num_heads:
            raise NotImplementedError("FlashGDN: num_v_heads ≠ num_heads (GVA) non supportato")
        p = next(m.parameters())
        H = getattr(m, "num_heads", m.a_proj.out_features)           # dimensioni lette dai pesi se mancano
        Kd = getattr(m, "head_k_dim", m.q_proj.out_features // H)
        Vd = getattr(m, "head_v_dim", m.v_proj.out_features // H)
        conv = getattr(m, "q_conv1d", None)
        new = cls(hidden_size=m.q_proj.in_features, num_heads=H, head_dim=Kd, expand_v=Vd / Kd,
                  use_gate=hasattr(m, "g_proj"), use_short_conv=conv is not None,
                  conv_size=conv.weight.shape[-1] if conv is not None else 4,
                  conv_bias=conv is not None and conv.bias is not None,
                  allow_neg_eigval=getattr(m, "allow_neg_eigval", False),
                  norm_eps=getattr(m.o_norm, "eps", 1e-5), layer_idx=getattr(m, "layer_idx", None))
        new.load_state_dict(m.state_dict(), strict=True)
        return new.to(device=p.device, dtype=p.dtype)


def replace_fla(model, verbose=True):
    """Sostituisce in place ogni fla.layers.GatedDeltaNet dentro model con flashgdn.nn.GatedDeltaNet.
    Ritorna il numero di strati sostituiti."""
    from fla.layers import GatedDeltaNet as FlaGDN
    n = 0
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, FlaGDN):
                setattr(mod, cname, GatedDeltaNet.from_fla(child))
                n += 1
    if verbose:
        print(f"⤷ FlashGDN: {n} strati GatedDeltaNet di fla sostituiti", flush=True)
    return n
