#!/usr/bin/env python3
"""
grace_cache.py — generazione con cache per Grace (denso o MoE): il contesto si calcola UNA volta, poi ogni token
nuovo costa solo un passo, invece di ricalcolare tutta la chat a ogni token.

Cosa tiene in memoria, per ogni strato:
  - GDN:        lo stato S [B,H,K,V] (kernel flashgdn) + gli ultimi 3 input delle convoluzioni corte q/k/v
  - attenzione: le chiavi e i valori già visti (KV cache), dopo QK-norm e RoPE

    from grace_cache import CachedLM
    c = CachedLM(model)
    logits = c.prefill(ids_tensor)     # [1, T] → logits dell'ultimo token
    logits = c.step(next_id)           # un token alla volta

Funziona con gli strati GDN di fla e con GatedDeltaNetTorch (stessi nomi dei parametri).
Senza GPU o senza flashgdn usa una versione ricorrente in PyTorch (lenta, ma serve per i test).
"""
import torch
import torch.nn.functional as F

try:
    from flashgdn import gdn_recurrent as _flashgdn
except Exception:                                    # niente CUDA / flashgdn: fallback in PyTorch
    _flashgdn = None


def _recurrent_torch(q, k, v, beta, g, scale, S):
    """Stessa regola del kernel, token per token (riferimento lento)."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    S = torch.zeros(B, H, K, V, device=q.device) if S is None else S
    q, k, v, beta, g = q.float(), k.float(), v.float(), beta.float(), g.float()
    out = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        pred = torch.einsum("bhk,bhkv->bhv", k[:, t], S)
        err = beta[:, t][..., None] * (v[:, t] - pred)
        S = S + k[:, t][..., :, None] * err[..., None, :]
        out.append(scale * torch.einsum("bhk,bhkv->bhv", q[:, t], S))
    return torch.stack(out, 1), S


def _recurrent(q, k, v, beta, g, S):
    scale = q.shape[-1] ** -0.5
    if _flashgdn is not None and q.is_cuda:
        return _flashgdn(q, k, v, beta, g, scale=scale, initial_state=S, output_final_state=True)
    return _recurrent_torch(q, k, v, beta, g, scale, S)


def _rope(x, cos, sin):
    x1, x2 = x.chunk(2, -1)
    return x * cos + torch.cat((-x2, x1), -1) * sin


def _l2norm(x, eps=1e-6):
    x = x.float()
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


class CachedLM:
    def __init__(self, model):
        self.m = model
        self.maxlen = model.cos.shape[2]             # posizioni RoPE disponibili (= seq del modello)
        self.reset()

    def reset(self):
        self.st = [dict() for _ in self.m.blocks]
        self.pos = 0

    # ── strati ───────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _conv(layer, xp, st, key):
        """Convoluzione corta causale + SiLU, ricordando gli ultimi W-1 input tra una chiamata e l'altra."""
        W = layer.weight.shape[-1]
        prev = st.get(key)
        if prev is None:
            prev = xp.new_zeros(xp.shape[0], W - 1, xp.shape[2])
        full = torch.cat([prev, xp], 1)                                   # [B, W-1+T, D]
        st[key] = full[:, -(W - 1):].detach()
        y = F.conv1d(full.transpose(1, 2), layer.weight.to(full.dtype),
                     None if layer.bias is None else layer.bias.to(full.dtype), groups=full.shape[2])
        return F.silu(y).transpose(1, 2)                                  # [B, T, D]

    def _gdn(self, m, x, st):
        B, T, _ = x.shape
        H, Kd, Vd = m.num_heads, m.head_k_dim, m.head_v_dim
        q = self._conv(m.q_conv1d, m.q_proj(x), st, "q").view(B, T, H, Kd)
        k = self._conv(m.k_conv1d, m.k_proj(x), st, "k").view(B, T, H, Kd)
        v = self._conv(m.v_conv1d, m.v_proj(x), st, "v").view(B, T, H, Vd)
        q, k = _l2norm(q), _l2norm(k)
        beta = torch.sigmoid(m.b_proj(x).float())
        g = -m.A_log.float().exp() * F.softplus(m.a_proj(x).float() + m.dt_bias.float())
        o, st["S"] = _recurrent(q, k, v.float(), beta, g, st.get("S"))
        gate = m.g_proj(x).view(B, T, H, Vd).float()                      # RMSNorm per testa × swish(gate)
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + m.o_norm.eps) * m.o_norm.weight.float() * F.silu(gate)
        return m.o_proj(o.to(x.dtype).reshape(B, T, H * Vd))

    def _attn(self, a, x, st):
        B, T, _ = x.shape
        q = a.qn(a.q(x).view(B, T, a.h, a.hd)).transpose(1, 2)
        k = a.kn(a.k(x).view(B, T, a.kv, a.hd)).transpose(1, 2)
        v = a.v(x).view(B, T, a.kv, a.hd).transpose(1, 2)
        cos = self.m.cos[..., self.pos:self.pos + T, :].to(q.dtype)
        sin = self.m.sin[..., self.pos:self.pos + T, :].to(q.dtype)
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        if "k" in st:
            k, v = torch.cat([st["k"], k], 2), torch.cat([st["v"], v], 2)
        st["k"], st["v"] = k, v
        rep = a.h // a.kv
        past = k.shape[2] - T
        if T == 1:
            mask, causal = None, False                                    # un token nuovo vede tutto il passato
        elif past == 0:
            mask, causal = None, True
        else:                                                             # più token nuovi con un passato
            mask = torch.ones(T, past + T, dtype=torch.bool, device=x.device).tril(past)
            causal = False
        y = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
                                           attn_mask=mask, is_causal=causal)
        y = y.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(a.g(x))
        return a.o(y)

    # ── modello ──────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _forward(self, idx):
        x = self.m.emb(idx)
        for b, st in zip(self.m.blocks, self.st):
            h = b.n1(x)
            mix = b.mix
            y = self._attn(mix, h, st) if hasattr(mix, "kn") else self._gdn(getattr(mix, "m", mix), h, st)
            x = x + y
            x = x + b.ffn(b.n2(x))
        self.pos += idx.shape[1]
        x = self.m.norm(x[:, -1:])
        return (x @ self.m.emb.weight.t())[:, -1]                         # [B, vocab]

    def prefill(self, idx):
        """idx: [1, T] (al massimo maxlen token: i più vecchi vengono tagliati). Ritorna i logits dell'ultimo."""
        self.reset()
        return self._forward(idx[:, -self.maxlen:])

    def step(self, token_id):
        return self._forward(torch.tensor([[int(token_id)]], device=self.m.emb.weight.device))

    def full(self):
        return self.pos >= self.maxlen
