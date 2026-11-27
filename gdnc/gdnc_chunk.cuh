// gdnc_chunk.cuh — forma A BLOCCHI: il kernel fa SOLO il passaggio di stato tra un blocco e l'altro.
//
// Tutto quello che dentro un blocco di C = 64 token si può fare in parallelo (γ, L, A, T, u, w, gli output)
// lo fa PyTorch. Resta una parte in sequenza, 1 passo per blocco (32 passi per 2048 token):
//
//   FORWARD, per ogni blocco n, con S = stato all'inizio del blocco:
//     Sst[n] = S
//     v_new  = u − w · S                           [C × V]
//     S      = last · S + kdᵀ · v_new              [K × V]
//
//   BACKWARD (dS = gradiente rispetto allo stato alla FINE del blocco, all'indietro):
//     dSnext[n] = dS
//     dvt       = dv_new_esterno + kd · dS          [C × V]
//     dS        = last · dS + dSst[n] − wᵀ · dvt
//
// Sono la STESSA struttura (due piccole moltiplicazioni tra matrici per blocco) con w e kd scambiati:
// un solo kernel, template BWD.
//
// v4: w/kd/X del passo dopo caricati IN PARALLELO al calcolo (cp.async + registri), niente attese sulla DRAM.
// v3: righe consecutive per thread + letture float4 (3× meno istruzioni sulla memoria condivisa),
//     griglia (colonne, BH) per riusare w/kd dalla L2.
// v2: niente più ciclo token per token dentro il blocco. Le colonne dello stato sono indipendenti,
// quindi ogni blocco CUDA prende 16 colonne (V = 128 → 8 blocchi CUDA per testa, ~8× più SM occupati).
// Lo stato S [K × 16] sta in memoria condivisa e ogni passo sono due mini-GEMM da memoria condivisa:
//   fase 1: X[c][j] = X ∓ Σ_i A[c][i] · S[i][j]       (1024 uscite, 8 per thread)
//   fase 2: S[i][j] = last·S ± Σ_c B[c][i] · X[c][j]   (1024 uscite, 8 per thread)
// Letture e scritture in memoria globale sono tutte a righe contigue (coalescenti).
//
// Layout (float32 contigui): u, v_new, dvt: [BH, N, C, V]   w, kd: [BH, N, C, K]   last: [BH, N]
//                            Sst, dSnext, dSst: [BH, N, K, V]   s0, s_fin, ds_fin, ds0: [BH, K, V]
#pragma once
#include <cuda_runtime.h>

#define GDNC_C 64       // token per blocco
#define GDNC_CB 16      // colonne dello stato per blocco CUDA
#define GDNC_SPT 128    // thread per blocco CUDA

// A: matrice della fase 1 ([C][K]: w nel forward, kd nel backward)
// Bm: matrice della fase 2 ([C][K]: kd nel forward, w nel backward)
// X: u (forward) / dv_new esterno (backward)        E: dSst (solo backward, può essere nullptr)
// init: s0 / ds_fin (può essere nullptr)            Y: v_new / dvt
// SS: Sst / dSnext                                  fin: s_fin / ds0 (può essere nullptr)
__device__ __forceinline__ void gdnc_cp16(float* smem, const float* gmem) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(gmem));
}
__device__ __forceinline__ void gdnc_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void gdnc_cp_wait() { asm volatile("cp.async.wait_group 0;\n" ::); }

// carica una matrice [C][K] del blocco di token in memoria condivisa [C][64] (zeri oltre K).
// K = 64: copia ASINCRONA (cp.async, 16 byte alla volta) → la GPU la fa mentre i thread calcolano.
__device__ __forceinline__ void gdnc_load_mat(float* dst, const float* src, int K, int t) {
    if (K == GDNC_C) {
        for (int q = t; q < GDNC_C * GDNC_C / 4; q += GDNC_SPT) gdnc_cp16(dst + 4 * q, src + 4 * q);
        gdnc_cp_commit();
    } else {
        for (int idx = t; idx < GDNC_C * GDNC_C; idx += GDNC_SPT) {
            const int c = idx / GDNC_C, i = idx % GDNC_C;
            dst[idx] = i < K ? src[c * K + i] : 0.0f;
        }
    }
}

template <bool BWD>
__global__ void __launch_bounds__(GDNC_SPT) statepass_kernel(
    const float* __restrict__ A, const float* __restrict__ Bm, const float* __restrict__ last,
    const float* __restrict__ X, const float* __restrict__ E, const float* __restrict__ init,
    float* __restrict__ Y, float* __restrict__ SS, float* __restrict__ fin,
    int N, int K, int V)
{
    // griglia (colonne, BH): i blocchi della STESSA testa sono vicini nell'ordine di lancio, quindi girano
    // insieme e w/kd di quel blocco di token arrivano dalla cache L2 invece che dalla DRAM 8 volte
    const int bh = blockIdx.y, j0 = blockIdx.x * GDNC_CB, t = threadIdx.x;
    const int jj = t % GDNC_CB, grp = t / GDNC_CB;          // grp: 0..7 → righe grp*8 .. grp*8+7
    const int j = j0 + jj;
    const bool act = j < V;
    const int Kp = (K + 3) & ~3;                             // le righe oltre K sono zero

    __shared__ __align__(16) float As[GDNC_C * GDNC_C];
    __shared__ __align__(16) float Bs[GDNC_C * GDNC_C];
    __shared__ float Ss[GDNC_C * GDNC_CB];
    __shared__ float Xs[GDNC_C * GDNC_CB];
    const float4* As4 = reinterpret_cast<const float4*>(As);
    const float4* Bs4 = reinterpret_cast<const float4*>(Bs);

    // X del blocco di token n: ogni thread ne porta 8 valori (righe idx/16 con idx = t + 128·q)
    auto load_x = [&](int n, float* xr) {
        const size_t blk = (size_t)bh * N + n;
#pragma unroll
        for (int q = 0; q < 8; q++) {
            const int idx = t + GDNC_SPT * q, r = idx / GDNC_CB, c2 = j0 + idx % GDNC_CB;
            xr[q] = c2 < V ? X[(blk * GDNC_C + r) * V + c2] : 0.0f;
        }
    };

    for (int idx = t; idx < GDNC_C * GDNC_CB; idx += GDNC_SPT) {
        const int i = idx / GDNC_CB, c2 = j0 + idx % GDNC_CB;
        Ss[idx] = (init != nullptr && i < K && c2 < V) ? init[((size_t)bh * K + i) * V + c2] : 0.0f;
    }
    float xr[8];
    {
        const int n0 = BWD ? N - 1 : 0;
        gdnc_load_mat(As, A + (size_t)(bh * N + n0) * GDNC_C * K, K, t);
        load_x(n0, xr);
#pragma unroll
        for (int q = 0; q < 8; q++) Xs[t + GDNC_SPT * q] = xr[q];
    }

    for (int step = 0; step < N; step++) {
        const int n = BWD ? N - 1 - step : step;
        const size_t blk = (size_t)bh * N + n;
        gdnc_cp_wait();
        __syncthreads();                                     // As e Xs del blocco n pronti, Ss aggiornato

        gdnc_load_mat(Bs, Bm + blk * GDNC_C * K, K, t);      // arriva mentre si fa la fase 1
        float e[8];
        if (BWD) {
#pragma unroll
            for (int m = 0; m < 8; m++) {
                const int i = grp * 8 + m;
                e[m] = (E != nullptr && act && i < K) ? E[(blk * K + i) * V + j] : 0.0f;
            }
        }
        for (int idx = t; idx < GDNC_C * GDNC_CB; idx += GDNC_SPT) {
            const int r = idx / GDNC_CB, c2 = j0 + idx % GDNC_CB;
            if (r < K && c2 < V) SS[(blk * K + r) * V + c2] = Ss[idx];      // stato all'inizio del blocco
        }

        // fase 1: X[c][j] ∓= Σ_i A[c][i] S[i][j]     (c = grp*8 + m; A letta 4 alla volta con float4)
        float acc[8];
#pragma unroll
        for (int m = 0; m < 8; m++) acc[m] = 0.0f;
        for (int i = 0; i < Kp; i += 4) {
            const float s0 = Ss[(i + 0) * GDNC_CB + jj], s1 = Ss[(i + 1) * GDNC_CB + jj];
            const float s2 = Ss[(i + 2) * GDNC_CB + jj], s3 = Ss[(i + 3) * GDNC_CB + jj];
#pragma unroll
            for (int m = 0; m < 8; m++) {
                const float4 a = As4[((grp * 8 + m) * GDNC_C + i) / 4];
                acc[m] += a.x * s0 + a.y * s1 + a.z * s2 + a.w * s3;
            }
        }
#pragma unroll
        for (int m = 0; m < 8; m++) {
            float& x = Xs[(grp * 8 + m) * GDNC_CB + jj];
            x = BWD ? x + acc[m] : x - acc[m];
        }
        gdnc_cp_wait();
        __syncthreads();                                     // Xs completo, Bs arrivato, As libero

        const bool more = step + 1 < N;
        if (more) {                                          // il blocco successivo arriva durante la fase 2
            const int nn = BWD ? n - 1 : n + 1;
            gdnc_load_mat(As, A + (size_t)(bh * N + nn) * GDNC_C * K, K, t);
            load_x(nn, xr);
        }
        for (int idx = t; idx < GDNC_C * GDNC_CB; idx += GDNC_SPT) {
            const int c = idx / GDNC_CB, c2 = j0 + idx % GDNC_CB;
            if (c2 < V) Y[(blk * GDNC_C + c) * V + c2] = Xs[idx];
        }

        // fase 2: S[i][j] = last·S ± Σ_c B[c][i] X[c][j]   (i = grp*8 + m; B letta con 2 float4)
#pragma unroll
        for (int m = 0; m < 8; m++) acc[m] = 0.0f;
#pragma unroll 4
        for (int c = 0; c < GDNC_C; c++) {
            const float x = Xs[c * GDNC_CB + jj];
            const float4 b0 = Bs4[(c * GDNC_C + grp * 8) / 4], b1 = Bs4[(c * GDNC_C + grp * 8) / 4 + 1];
            acc[0] += b0.x * x; acc[1] += b0.y * x; acc[2] += b0.z * x; acc[3] += b0.w * x;
            acc[4] += b1.x * x; acc[5] += b1.y * x; acc[6] += b1.z * x; acc[7] += b1.w * x;
        }
        const float lst = last[blk];
#pragma unroll
        for (int m = 0; m < 8; m++) {
            const int i = grp * 8 + m;
            if (i < K) {
                float& s = Ss[i * GDNC_CB + jj];
                s = BWD ? lst * s + e[m] - acc[m] : lst * s + acc[m];
            }
        }
        __syncthreads();                                     // tutti hanno finito di leggere Xs
        if (more) {
#pragma unroll
            for (int q = 0; q < 8; q++) Xs[t + GDNC_SPT * q] = xr[q];
        }
    }

    __syncthreads();
    if (fin != nullptr) {
        for (int idx = t; idx < GDNC_C * GDNC_CB; idx += GDNC_SPT) {
            const int i = idx / GDNC_CB, c2 = j0 + idx % GDNC_CB;
            if (i < K && c2 < V) fin[((size_t)bh * K + i) * V + c2] = Ss[idx];
        }
    }
}

// K fino a 64 (una riga di stato per ciascuno degli 8×8 slot), V qualsiasi
inline bool statepass_ok(int K, int V) { return K <= 64 && V >= 1; }

inline bool statepass_fwd_launch(const float* u, const float* w, const float* kd, const float* last, const float* s0,
                                 float* vnew, float* sst, float* s_fin, int BH, int N, int K, int V, cudaStream_t st) {
    if (!statepass_ok(K, V)) return false;
    const dim3 grid((V + GDNC_CB - 1) / GDNC_CB, BH);
    statepass_kernel<false><<<grid, GDNC_SPT, 0, st>>>(w, kd, last, u, nullptr, s0, vnew, sst, s_fin, N, K, V);
    return true;
}

inline bool statepass_bwd_launch(const float* w, const float* kd, const float* last, const float* dvext,
                                 const float* dsst, const float* ds_fin, float* dvt, float* dsnext, float* ds0,
                                 int BH, int N, int K, int V, cudaStream_t st) {
    if (!statepass_ok(K, V)) return false;
    const dim3 grid((V + GDNC_CB - 1) / GDNC_CB, BH);
    statepass_kernel<true><<<grid, GDNC_SPT, 0, st>>>(kd, w, last, dvext, dsst, ds_fin, dvt, dsnext, ds0, N, K, V);
    return true;
}
