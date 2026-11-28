// flashgdn_opt.cuh — versione OTTIMIZZATA dei kernel ricorrenti (inferenza, forward di training, backward).
// La matematica è identica a flashgdn_kernel.cuh / flashgdn_bwd_kernel.cuh (che restano come versione "da studiare").
//
// Cosa cambia per andare più veloci:
//
// 1. PIÙ THREAD PER COLONNA. Prima: 1 thread = 1 colonna j con tutte le K righe → con B=4, H=12, V=128 erano
//    48 blocchi da 4 warp: la GPU (46 multiprocessori) aveva ~4 warp ciascuno, troppo pochi per nascondere
//    le attese della memoria. Ora ogni colonna è divisa tra P = 4 thread vicini (ognuno ha K/4 righe):
//    4 volte i thread, 4 volte meno registri per thread, e le somme lungo K tra i 4 thread si fanno con
//    __shfl_xor_sync (istruzioni da un ciclo, senza memoria).
//
// 2. NIENTE atomicAdd IN MEMORIA GLOBALE nel backward. Prima: per ogni token, ogni warp faceva ~2K
//    atomicAdd globali (lentissimi, e in fila sullo stesso indirizzo). Ora: somma dentro il warp con gli
//    shuffle → somma tra i warp in memoria CONDIVISA (atomicAdd condivisi: veloci) → un solo thread per
//    riga scrive il risultato in globale. Tutto il V di una testa sta in un blocco solo (fino a 128).
//
// 3. LAYOUT "PRIVATO" PER CHECKPOINT E BUFFER: ogni thread legge/scrive posizioni consecutive a quelle del
//    thread vicino (accessi "coalescenti": la memoria li serve in un colpo solo).
//
// Disposizione dei thread nel blocco (P = 4):
//   tid = threadIdx.x,  sub = tid % 4  (quale quarto delle righe),  col = tid / 4  (quale colonna j)
//   il thread ha le righe i = sub*R … sub*R + R-1   (R = KMAX/4)
//   in un warp: 8 colonne × 4 sub.   Somma lungo K (stessa colonna): xor 1, 2.   Somma lungo V nel warp: xor 4, 8, 16.
#pragma once
#include <cuda_runtime.h>

#define FGDN_P 4
#define FGDN_CK 64

__device__ __forceinline__ float sum_sub(float x) {             // somma tra i 4 thread della stessa colonna
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    return x;
}
__device__ __forceinline__ float sum_cols(float x) {            // somma tra le 8 colonne del warp (stesso sub)
    x += __shfl_xor_sync(0xffffffffu, x, 4);
    x += __shfl_xor_sync(0xffffffffu, x, 8);
    x += __shfl_xor_sync(0xffffffffu, x, 16);
    return x;
}

inline int flashgdn_kmax(int K) { return K <= 16 ? 16 : K <= 32 ? 32 : K <= 64 ? 64 : 128; }
inline int flashgdn_cols(int V) { return (V + 7) / 8 * 8; }          // colonne arrotondate: warp interi
// numeri per "slot" (uno stato completo di una testa) nel layout privato
inline int flashgdn_slot(int K, int V) { return flashgdn_kmax(K) * flashgdn_cols(V); }

// Quanti token si caricano insieme in memoria condivisa: q e k di TB token occupano 2·TB·KM·4 byte = 32 KB.
template <int KM> struct Tb { static constexpr int v = (4096 / KM) < 64 ? (4096 / KM) : 64; };

// carica in memoria condivisa q, k (TB×KM), e^g e β dei token [c0, c0+n): UNA lettura grande e parallela,
// invece di 5 letture piccole e in fila a ogni token
template <int KM>
__device__ __forceinline__ void load_chunk(const float* __restrict__ q, const float* __restrict__ k,
                                           const float* __restrict__ beta, const float* __restrict__ g,
                                           float* qs, float* ks, float* gs, float* bs,
                                           int b, int h, int T, int H, int K, int c0, int n, bool want_q) {
    const int tid = threadIdx.x, NT = blockDim.x;
    for (int idx = tid; idx < n * KM; idx += NT) {
        const int tt = idx / KM, i = idx % KM;
        const size_t row = (size_t)(b * T + c0 + tt) * H + h;
        ks[idx] = i < K ? k[row * K + i] : 0.0f;
        if (want_q) qs[idx] = i < K ? q[row * K + i] : 0.0f;
    }
    for (int tt = tid; tt < n; tt += NT) {
        const size_t row = (size_t)(b * T + c0 + tt) * H + h;
        gs[tt] = expf(g[row]);
        bs[tt] = beta[row];
    }
}

// ── forward (inferenza e training) ───────────────────────────────────────────────────────────────
// ckpt (opzionale): [B*H, NSEG, slot] — stato prima del token seg*CK, layout privato [r][tid]
// Dentro un gruppo di TB token NON c'è nessuna __syncthreads: ogni thread va per conto suo.
template <int R>
__global__ void __launch_bounds__(512) gdn_fwd_opt(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g, const float* __restrict__ s0,
    float* __restrict__ o, float* __restrict__ s_out, float* __restrict__ ckpt,
    int T, int H, int K, int V, int NSEG, float scale)
{
    constexpr int KM = R * FGDN_P, TB = Tb<KM>::v;
    const int bh = blockIdx.x, b = bh / H, h = bh % H;
    const int tid = threadIdx.x, NT = blockDim.x;
    const int sub = tid % FGDN_P, j = tid / FGDN_P;
    const bool active = j < V;
    __shared__ float qs[TB * KM], ks[TB * KM], gs[TB], bs[TB];

    float s[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        const int i = sub * R + r;
        s[r] = (s0 != nullptr && active && i < K) ? s0[((size_t)bh * K + i) * V + j] : 0.0f;
    }

    for (int c0 = 0; c0 < T; c0 += TB) {
        const int n = min(TB, T - c0);
        __syncthreads();                                         // tutti hanno finito il gruppo precedente
        load_chunk<KM>(q, k, beta, g, qs, ks, gs, bs, b, h, T, H, K, c0, n, true);
        __syncthreads();

        for (int tt = 0; tt < n; tt++) {
            const int t = c0 + tt;
            const size_t row = (size_t)(b * T + t) * H + h;
            if (ckpt != nullptr && t % FGDN_CK == 0) {
                float* c = ckpt + ((size_t)bh * NSEG + t / FGDN_CK) * R * NT;
#pragma unroll
                for (int r = 0; r < R; r++) c[r * NT + tid] = s[r];
            }
            const float* kt = ks + tt * KM + sub * R;
            const float* qt = qs + tt * KM + sub * R;
            const float alpha = gs[tt], bt = bs[tt];
            const float vj = active ? v[row * V + j] : 0.0f;
            float pred = 0.0f;
#pragma unroll
            for (int r = 0; r < R; r++) { s[r] *= alpha; pred += kt[r] * s[r]; }
            pred = sum_sub(pred);
            const float err = active ? bt * (vj - pred) : 0.0f;
            float out = 0.0f;
#pragma unroll
            for (int r = 0; r < R; r++) { s[r] += kt[r] * err; out += qt[r] * s[r]; }
            out = sum_sub(out);
            if (sub == 0 && active) o[row * V + j] = scale * out;
        }
    }

    if (s_out != nullptr && active) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            const int i = sub * R + r;
            if (i < K) s_out[((size_t)bh * K + i) * V + j] = s[r];
        }
    }
}

// ── backward ────────────────────────────────────────────────────────────────────────────────────
// buf: [B*H, CK, slot] spazio di lavoro. Tutte le uscite si SCRIVONO (niente azzeramento richiesto).
// Le somme di un token vanno in red[t % 2]: mentre si scrivono quelle del token t, il token dopo accumula
// nell'altro buffer → una sola __syncthreads per token invece di due.
template <int R>
__global__ void __launch_bounds__(512) gdn_bwd_opt(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g,
    const float* __restrict__ ckpt, const float* __restrict__ dO, const float* __restrict__ ds_out,
    float* __restrict__ dq, float* __restrict__ dk, float* __restrict__ dv,
    float* __restrict__ dbeta, float* __restrict__ dg, float* __restrict__ ds0,
    float* __restrict__ buf, int T, int H, int K, int V, int NSEG, float scale)
{
    constexpr int KM = R * FGDN_P, TB = Tb<KM>::v;
    const int bh = blockIdx.x, b = bh / H, h = bh % H;
    const int tid = threadIdx.x, NT = blockDim.x, lane = tid & 31;
    const int sub = tid % FGDN_P, j = tid / FGDN_P;
    const bool active = j < V;
    __shared__ float qs[TB * KM], ks[TB * KM], gs[TB], bs[TB];
    __shared__ float red_dq[2][KM], red_dk[2][KM], red_s[2][2];
    float* mybuf = buf + (size_t)bh * FGDN_CK * R * NT;

    for (int i = tid; i < 2 * KM; i += NT) { (&red_dq[0][0])[i] = 0.0f; (&red_dk[0][0])[i] = 0.0f; }
    if (tid < 4) (&red_s[0][0])[tid] = 0.0f;

    float ds[R], sp[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        const int i = sub * R + r;
        ds[r] = (ds_out != nullptr && active && i < K) ? ds_out[((size_t)bh * K + i) * V + j] : 0.0f;
    }

    for (int seg = NSEG - 1; seg >= 0; seg--) {
        const int t0 = seg * FGDN_CK, t1 = min(T, t0 + FGDN_CK);

        // 1) ricalcolo degli stati del blocco di token dal checkpoint (avanti, senza sincronizzazioni per token)
        const float* c = ckpt + ((size_t)bh * NSEG + seg) * R * NT;
#pragma unroll
        for (int r = 0; r < R; r++) sp[r] = c[r * NT + tid];
        for (int c0 = t0; c0 < t1; c0 += TB) {
            const int n = min(TB, t1 - c0);
            __syncthreads();
            load_chunk<KM>(q, k, beta, g, qs, ks, gs, bs, b, h, T, H, K, c0, n, false);
            __syncthreads();
            for (int tt = 0; tt < n; tt++) {
                const int t = c0 + tt;
                const size_t row = (size_t)(b * T + t) * H + h;
#pragma unroll
                for (int r = 0; r < R; r++) mybuf[((size_t)(t - t0) * R + r) * NT + tid] = sp[r];
                const float* kt = ks + tt * KM + sub * R;
                const float alpha = gs[tt], bt = bs[tt];
                const float vj = active ? v[row * V + j] : 0.0f;
                float pred = 0.0f;
#pragma unroll
                for (int r = 0; r < R; r++) { sp[r] *= alpha; pred += kt[r] * sp[r]; }
                pred = sum_sub(pred);
                const float err = active ? bt * (vj - pred) : 0.0f;
#pragma unroll
                for (int r = 0; r < R; r++) sp[r] += kt[r] * err;
            }
        }

        // 2) backward dei token del blocco, dall'ultimo al primo, a gruppi di TB
        for (int c0 = t0 + ((t1 - 1 - t0) / TB) * TB; c0 >= t0; c0 -= TB) {
            const int n = min(TB, t1 - c0);
            __syncthreads();
            load_chunk<KM>(q, k, beta, g, qs, ks, gs, bs, b, h, T, H, K, c0, n, true);
            __syncthreads();

            for (int tt = n - 1; tt >= 0; tt--) {
                const int t = c0 + tt, par = t & 1;
                const size_t row = (size_t)(b * T + t) * H + h;
                const float* kt = ks + tt * KM;
                const float* qt = qs + tt * KM;
                const float alpha = gs[tt], bt = bs[tt];
                const float dOj = active ? dO[row * V + j] : 0.0f;
                const float vj = active ? v[row * V + j] : 0.0f;
#pragma unroll
                for (int r = 0; r < R; r++) sp[r] = mybuf[((size_t)(t - t0) * R + r) * NT + tid];

                float p = 0.0f;                                      // p = (αS_prec)ᵀ k
#pragma unroll
                for (int r = 0; r < R; r++) p += kt[sub * R + r] * alpha * sp[r];
                p = sum_sub(p);
                const float e = active ? bt * (vj - p) : 0.0f;

                // o = scale·Sᵀq :  dS += scale·q⊗dO ,  dq_i = scale · Σ_j S_ij dO_j
                float de = 0.0f;
#pragma unroll
                for (int r = 0; r < R; r++) {
                    const int i = sub * R + r;
                    ds[r] += scale * qt[i] * dOj;
                    const float x = sum_cols(scale * (alpha * sp[r] + kt[i] * e) * dOj);
                    if (lane < FGDN_P && x != 0.0f) atomicAdd(&red_dq[par][i], x);
                    de += ds[r] * kt[i];
                }
                de = sum_sub(de);

                if (sub == 0 && active) dv[row * V + j] = bt * de;
                const float dp = -bt * de;

                float dgp = 0.0f;
#pragma unroll
                for (int r = 0; r < R; r++) {
                    const int i = sub * R + r;
                    const float dA = ds[r] + kt[i] * dp;
                    const float x = sum_cols(ds[r] * e + alpha * sp[r] * dp);
                    if (lane < FGDN_P && x != 0.0f) atomicAdd(&red_dk[par][i], x);
                    dgp += dA * sp[r];
                    ds[r] = alpha * dA;
                }
                float xb = (sub == 0) ? de * (vj - p) : 0.0f, xg = alpha * dgp;
                xb = sum_sub(sum_cols(xb));
                xg = sum_sub(sum_cols(xg));
                if (lane == 0) { atomicAdd(&red_s[par][0], xb); atomicAdd(&red_s[par][1], xg); }
                __syncthreads();

                // scrive le somme del token t e azzera il suo buffer (il token dopo usa l'altro)
                for (int i = tid; i < K; i += NT) {
                    dq[row * K + i] = red_dq[par][i]; dk[row * K + i] = red_dk[par][i];
                    red_dq[par][i] = 0.0f; red_dk[par][i] = 0.0f;
                }
                if (tid == 0) {
                    dbeta[row] = red_s[par][0]; dg[row] = red_s[par][1];
                    red_s[par][0] = 0.0f; red_s[par][1] = 0.0f;
                }
            }
        }
    }

    if (ds0 != nullptr && active) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            const int i = sub * R + r;
            if (i < K) ds0[((size_t)bh * K + i) * V + j] = ds[r];
        }
    }
}

// ── lanci ────────────────────────────────────────────────────────────────────────────────────────
#define FGDN_DISPATCH_R(K, ...)                                         \
    if ((K) <= 16)       { constexpr int RR = 4;  __VA_ARGS__; }        \
    else if ((K) <= 32)  { constexpr int RR = 8;  __VA_ARGS__; }        \
    else if ((K) <= 64)  { constexpr int RR = 16; __VA_ARGS__; }        \
    else if ((K) <= 128) { constexpr int RR = 32; __VA_ARGS__; }        \
    else return false;

// fino a V = 128 (4 × 128 = 512 thread): così ogni thread può usare fino a 128 registri senza "traboccare"
// in memoria lenta. Per V più grandi l'estensione usa i kernel semplici.
inline bool flashgdn_opt_ok(int K, int V) { return K <= 128 && V <= 128; }

inline bool flashgdn_fwd_opt_launch(const float* q, const float* k, const float* v, const float* beta, const float* g,
                                const float* s0, float* o, float* s_out, float* ckpt,
                                int B, int T, int H, int K, int V, float scale, cudaStream_t st) {
    if (!flashgdn_opt_ok(K, V)) return false;
    const int nt = flashgdn_cols(V) * FGDN_P, nseg = (T + FGDN_CK - 1) / FGDN_CK;
    FGDN_DISPATCH_R(K, gdn_fwd_opt<RR><<<B * H, nt, 0, st>>>(q, k, v, beta, g, s0, o, s_out, ckpt,
                                                               T, H, K, V, nseg, scale))
    return true;
}

inline bool flashgdn_bwd_opt_launch(const float* q, const float* k, const float* v, const float* beta, const float* g,
                                const float* ckpt, const float* dO, const float* ds_out,
                                float* dq, float* dk, float* dv, float* dbeta, float* dg, float* ds0, float* buf,
                                int B, int T, int H, int K, int V, float scale, cudaStream_t st) {
    if (!flashgdn_opt_ok(K, V)) return false;
    const int nt = flashgdn_cols(V) * FGDN_P, nseg = (T + FGDN_CK - 1) / FGDN_CK;
    FGDN_DISPATCH_R(K, gdn_bwd_opt<RR><<<B * H, nt, 0, st>>>(q, k, v, beta, g, ckpt, dO, ds_out,
                                                               dq, dk, dv, dbeta, dg, ds0, buf,
                                                               T, H, K, V, nseg, scale))
    return true;
}
