// flashgdn_kernel.cuh — Gated DeltaNet, forma ricorrente, in CUDA (solo forward: inferenza).
//
// È la stessa cosa di gdn_recurrent() in flashgdn.c, ma con tutte le teste e tutto il batch in parallelo:
//   - un blocco CUDA per ogni (batch, testa)
//   - dentro il blocco, un thread per ogni colonna j dello stato S [K×V]
//   - ogni thread tiene la SUA colonna S[:, j] nei registri (velocissimi) per tutta la sequenza
// Le colonne sono indipendenti tra loro (l'errore della colonna j dipende solo da S[:, j]),
// quindi i thread non devono mai scambiarsi risultati: l'unica cosa in comune sono q_t e k_t,
// che si caricano una volta per token in memoria condivisa.
//
// Per ogni token t, il thread j fa (con α = e^g):
//   S[:,j] ← α·S[:,j]
//   err    = β·(v[j] − k·S[:,j])
//   S[:,j] ← S[:,j] + k·err
//   o[j]   = scale · q·S[:,j]
//
// Layout dei tensori (come fla e gdn_torch, float32, contigui):
//   q, k: [B, T, H, K]   v, o: [B, T, H, V]   beta, g: [B, T, H]   stato: [B, H, K, V]
#pragma once
#include <cuda_runtime.h>

template <int KMAX>
__global__ void gdn_recurrent_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g,
    const float* __restrict__ s0,        // stato iniziale [B,H,K,V] oppure nullptr (= zeri)
    float* __restrict__ o,               // output [B,T,H,V]
    float* __restrict__ s_out,           // stato finale [B,H,K,V] oppure nullptr
    int T, int H, int K, int V, float scale)
{
    const int bh = blockIdx.x;                       // quale (batch, testa)
    const int b = bh / H, h = bh % H;
    const int j = blockIdx.y * blockDim.x + threadIdx.x;   // quale colonna dello stato
    const bool active = j < V;

    __shared__ float qs[KMAX];
    __shared__ float ks[KMAX];

    // la colonna S[:, j] nei registri: KMAX è una costante di compilazione e i cicli sono srotolati,
    // così il compilatore può tenere l'array in registri invece che in memoria lenta
    float s[KMAX];
#pragma unroll
    for (int i = 0; i < KMAX; i++)
        s[i] = (s0 != nullptr && active && i < K) ? s0[((size_t)bh * K + i) * V + j] : 0.0f;

    for (int t = 0; t < T; t++) {
        const size_t row = (size_t)(b * T + t) * H + h;    // indice di (b, t, h)

        // q_t e k_t servono a tutti i thread del blocco: li carichiamo una volta in memoria condivisa
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            qs[i] = q[row * K + i];
            ks[i] = k[row * K + i];
        }
        __syncthreads();

        if (active) {
            const float alpha = expf(g[row]);
            const float bt = beta[row];

            float pred = 0.0f;                         // k·S[:,j] dopo il decadimento
#pragma unroll
            for (int i = 0; i < KMAX; i++)
                if (i < K) { s[i] *= alpha; pred += ks[i] * s[i]; }

            const float err = bt * (v[row * V + j] - pred);

            float out = 0.0f;                          // q·S[:,j] dopo la scrittura
#pragma unroll
            for (int i = 0; i < KMAX; i++)
                if (i < K) { s[i] += ks[i] * err; out += qs[i] * s[i]; }

            o[row * V + j] = scale * out;
        }
        __syncthreads();                               // prima di sovrascrivere qs/ks col token dopo
    }

    if (s_out != nullptr && active) {
#pragma unroll
        for (int i = 0; i < KMAX; i++)
            if (i < K) s_out[((size_t)bh * K + i) * V + j] = s[i];
    }
}

// Sceglie KMAX (16/32/64/128) e lancia. Ritorna false se K > 128.
inline bool gdn_recurrent_launch(
    const float* q, const float* k, const float* v, const float* beta, const float* g,
    const float* s0, float* o, float* s_out,
    int B, int T, int H, int K, int V, float scale, cudaStream_t stream)
{
    const int threads = V >= 128 ? 128 : ((V + 31) / 32) * 32;     // multiplo di 32 (un "warp")
    const dim3 grid(B * H, (V + threads - 1) / threads);
#define FGDN_LAUNCH(KM) gdn_recurrent_kernel<KM><<<grid, threads, 0, stream>>>( \
        q, k, v, beta, g, s0, o, s_out, T, H, K, V, scale)
    if (K <= 16)       FGDN_LAUNCH(16);
    else if (K <= 32)  FGDN_LAUNCH(32);
    else if (K <= 64)  FGDN_LAUNCH(64);
    else if (K <= 128) FGDN_LAUNCH(128);
    else return false;
#undef FGDN_LAUNCH
    return true;
}
