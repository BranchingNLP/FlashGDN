// flashgdn_bwd_kernel.cuh — training: forward con checkpoint dello stato + backward della forma ricorrente.
//
// È flashgdn_bwd.c in CUDA. Stessa organizzazione del forward: un blocco per (batch, testa), un thread per
// colonna j dello stato. Due problemi in più rispetto al forward:
//
// 1. Il backward ha bisogno dello stato PRIMA di ogni token, ma salvarli tutti costerebbe troppa memoria
//    (T × K × V per testa). Il forward salva lo stato solo ogni CK token ("checkpoint"); il backward,
//    blocco di token per blocco di token dall'ultimo al primo, li ricalcola partendo dal checkpoint e li
//    tiene in un buffer temporaneo grande solo CK token.
//
// 2. dq, dk, dβ e dg sono SOMME su tutte le colonne j (es. dq_i = scale · Σ_j S_ij dO_j): ogni thread ha
//    solo il suo pezzo. Si sommano prima dentro il warp (32 thread, istruzioni __shfl_down_sync, velocissime)
//    e poi un solo thread per warp aggiunge il risultato in memoria globale con atomicAdd.
//    Per questo i thread "spenti" (j ≥ V) partecipano comunque alle somme, con contributo 0.
#pragma once
#include <cuda_runtime.h>

#define FGDN_CK 64                                   // ogni quanti token si salva lo stato

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_down_sync(0xffffffffu, x, off);
    return x;                                        // il totale è nel lane 0
}

__device__ __forceinline__ void warp_add(float* dst, float x) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0 && x != 0.0f) atomicAdd(dst, x);
}

// ── forward con checkpoint ──────────────────────────────────────────────────────────────────────
// ckpt: [B*H, NSEG, K, V], ckpt[seg] = stato PRIMA del token seg*CK
template <int KMAX>
__global__ void gdn_fwd_ckpt_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g, const float* __restrict__ s0,
    float* __restrict__ o, float* __restrict__ s_out, float* __restrict__ ckpt,
    int T, int H, int K, int V, int NSEG, float scale)
{
    const int bh = blockIdx.x, b = bh / H, h = bh % H;
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    const bool active = j < V;
    __shared__ float qs[KMAX], ks[KMAX];

    float s[KMAX];
#pragma unroll
    for (int i = 0; i < KMAX; i++)
        s[i] = (s0 != nullptr && active && i < K) ? s0[((size_t)bh * K + i) * V + j] : 0.0f;

    for (int t = 0; t < T; t++) {
        const size_t row = (size_t)(b * T + t) * H + h;
        if (t % FGDN_CK == 0 && active) {
            float* c = ckpt + ((size_t)bh * NSEG + t / FGDN_CK) * K * V;
#pragma unroll
            for (int i = 0; i < KMAX; i++) if (i < K) c[i * V + j] = s[i];
        }
        for (int i = threadIdx.x; i < K; i += blockDim.x) { qs[i] = q[row * K + i]; ks[i] = k[row * K + i]; }
        __syncthreads();
        if (active) {
            const float alpha = expf(g[row]), bt = beta[row];
            float pred = 0.0f;
#pragma unroll
            for (int i = 0; i < KMAX; i++) if (i < K) { s[i] *= alpha; pred += ks[i] * s[i]; }
            const float err = bt * (v[row * V + j] - pred);
            float out = 0.0f;
#pragma unroll
            for (int i = 0; i < KMAX; i++) if (i < K) { s[i] += ks[i] * err; out += qs[i] * s[i]; }
            o[row * V + j] = scale * out;
        }
        __syncthreads();
    }
    if (s_out != nullptr && active) {
#pragma unroll
        for (int i = 0; i < KMAX; i++) if (i < K) s_out[((size_t)bh * K + i) * V + j] = s[i];
    }
}

// ── backward ────────────────────────────────────────────────────────────────────────────────────
// dq, dk, dbeta, dg devono arrivare AZZERATI (si accumula con atomicAdd). dv e ds0 si scrivono direttamente.
// buf: [B*H, CK, K, V] spazio di lavoro per gli stati ricalcolati di un blocco di token.
template <int KMAX>
__global__ void gdn_bwd_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g,
    const float* __restrict__ ckpt, const float* __restrict__ dO, const float* __restrict__ ds_out,
    float* __restrict__ dq, float* __restrict__ dk, float* __restrict__ dv,
    float* __restrict__ dbeta, float* __restrict__ dg, float* __restrict__ ds0,
    float* __restrict__ buf, int T, int H, int K, int V, int NSEG, float scale)
{
    const int bh = blockIdx.x, b = bh / H, h = bh % H;
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    const bool active = j < V;
    __shared__ float qs[KMAX], ks[KMAX];
    float* mybuf = buf + (size_t)bh * FGDN_CK * K * V;

    float ds[KMAX];                                  // dS[:, j]: quanto la loss dipende dalla memoria
#pragma unroll
    for (int i = 0; i < KMAX; i++)
        ds[i] = (ds_out != nullptr && active && i < K) ? ds_out[((size_t)bh * K + i) * V + j] : 0.0f;

    float sp[KMAX];                                  // stato prima del token corrente (colonna j)

    for (int seg = NSEG - 1; seg >= 0; seg--) {
        const int t0 = seg * FGDN_CK, t1 = min(T, t0 + FGDN_CK);

        // 1) ricalcolo degli stati del blocco di token, partendo dal checkpoint
        const float* c = ckpt + ((size_t)bh * NSEG + seg) * K * V;
#pragma unroll
        for (int i = 0; i < KMAX; i++) sp[i] = (active && i < K) ? c[i * V + j] : 0.0f;
        for (int t = t0; t < t1; t++) {
            const size_t row = (size_t)(b * T + t) * H + h;
            if (active) {
#pragma unroll
                for (int i = 0; i < KMAX; i++) if (i < K) mybuf[((size_t)(t - t0) * K + i) * V + j] = sp[i];
            }
            for (int i = threadIdx.x; i < K; i += blockDim.x) ks[i] = k[row * K + i];
            __syncthreads();
            if (active) {
                const float alpha = expf(g[row]), bt = beta[row];
                float pred = 0.0f;
#pragma unroll
                for (int i = 0; i < KMAX; i++) if (i < K) { sp[i] *= alpha; pred += ks[i] * sp[i]; }
                const float err = bt * (v[row * V + j] - pred);
#pragma unroll
                for (int i = 0; i < KMAX; i++) if (i < K) sp[i] += ks[i] * err;
            }
            __syncthreads();
        }

        // 2) backward dei token del blocco, dall'ultimo al primo
        for (int t = t1 - 1; t >= t0; t--) {
            const size_t row = (size_t)(b * T + t) * H + h;
            for (int i = threadIdx.x; i < K; i += blockDim.x) { qs[i] = q[row * K + i]; ks[i] = k[row * K + i]; }
            __syncthreads();

            const float alpha = expf(g[row]), bt = beta[row];
            const float dOj = active ? dO[row * V + j] : 0.0f;
            const float vj = active ? v[row * V + j] : 0.0f;
#pragma unroll
            for (int i = 0; i < KMAX; i++)
                sp[i] = (active && i < K) ? mybuf[((size_t)(t - t0) * K + i) * V + j] : 0.0f;

            // forward del token, ricalcolato: p = (αS_prec)ᵀ k,  e = β (v − p)
            float p = 0.0f;
#pragma unroll
            for (int i = 0; i < KMAX; i++) if (i < K) p += ks[i] * alpha * sp[i];
            const float e = active ? bt * (vj - p) : 0.0f;

            // o = scale · Sᵀq  →  dS += scale·q⊗dO ;  dq_i = scale · Σ_j S_ij dO_j
#pragma unroll
            for (int i = 0; i < KMAX; i++) {
                if (i < K) {
                    ds[i] += scale * qs[i] * dOj;
                    warp_add(&dq[row * K + i], scale * (alpha * sp[i] + ks[i] * e) * dOj);
                }
            }

            // S = A + k⊗e  →  de_j = Σ_i dS_ij k_i
            float de = 0.0f;
#pragma unroll
            for (int i = 0; i < KMAX; i++) if (i < K) de += ds[i] * ks[i];

            // e = β (v − p)  →  dv, dβ, dp
            if (active) dv[row * V + j] = bt * de;
            warp_add(&dbeta[row], de * (vj - p));
            const float dp = -bt * de;

            // dA = dS + k⊗dp ;  dk_i = Σ_j (dS_ij e_j + A_ij dp_j) ;  dg = α Σ dA⊙S_prec ;  dS_prec = α dA
            float dgp = 0.0f;
#pragma unroll
            for (int i = 0; i < KMAX; i++) {
                if (i < K) {
                    const float dA = ds[i] + ks[i] * dp;
                    warp_add(&dk[row * K + i], ds[i] * e + alpha * sp[i] * dp);
                    dgp += dA * sp[i];
                    ds[i] = alpha * dA;
                }
            }
            warp_add(&dg[row], alpha * dgp);
            __syncthreads();                              // prima di sovrascrivere qs/ks
        }
        __syncthreads();                                  // prima di riusare buf col blocco precedente
    }

    if (ds0 != nullptr && active) {
#pragma unroll
        for (int i = 0; i < KMAX; i++) if (i < K) ds0[((size_t)bh * K + i) * V + j] = ds[i];
    }
}

inline int flashgdn_threads(int V) { return V >= 128 ? 128 : ((V + 31) / 32) * 32; }

#define FGDN_DISPATCH(K, ...)                                  \
    if ((K) <= 16)       { constexpr int KM = 16;  __VA_ARGS__; } \
    else if ((K) <= 32)  { constexpr int KM = 32;  __VA_ARGS__; } \
    else if ((K) <= 64)  { constexpr int KM = 64;  __VA_ARGS__; } \
    else if ((K) <= 128) { constexpr int KM = 128; __VA_ARGS__; } \
    else return false;

inline bool gdn_fwd_ckpt_launch(const float* q, const float* k, const float* v, const float* beta, const float* g,
                                const float* s0, float* o, float* s_out, float* ckpt,
                                int B, int T, int H, int K, int V, float scale, cudaStream_t st) {
    const int th = flashgdn_threads(V), nseg = (T + FGDN_CK - 1) / FGDN_CK;
    const dim3 grid(B * H, (V + th - 1) / th);
    FGDN_DISPATCH(K, gdn_fwd_ckpt_kernel<KM><<<grid, th, 0, st>>>(q, k, v, beta, g, s0, o, s_out, ckpt,
                                                                   T, H, K, V, nseg, scale))
    return true;
}

inline bool gdn_bwd_launch(const float* q, const float* k, const float* v, const float* beta, const float* g,
                           const float* ckpt, const float* dO, const float* ds_out,
                           float* dq, float* dk, float* dv, float* dbeta, float* dg, float* ds0, float* buf,
                           int B, int T, int H, int K, int V, float scale, cudaStream_t st) {
    const int th = flashgdn_threads(V), nseg = (T + FGDN_CK - 1) / FGDN_CK;
    const dim3 grid(B * H, (V + th - 1) / th);
    FGDN_DISPATCH(K, gdn_bwd_kernel<KM><<<grid, th, 0, st>>>(q, k, v, beta, g, ckpt, dO, ds_out,
                                                              dq, dk, dv, dbeta, dg, ds0, buf,
                                                              T, H, K, V, nseg, scale))
    return true;
}
