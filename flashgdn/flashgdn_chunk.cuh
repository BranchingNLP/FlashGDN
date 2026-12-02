// flashgdn_chunk.cuh — forma A BLOCCHI: il kernel fa SOLO il passaggio di stato tra un blocco e l'altro.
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
// v5: i tensori grandi possono essere bf16 (TM): metà dei byte da muovere, metà memoria condivisa.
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
#include <cuda_bf16.h>

#define FGDN_C 64       // token per blocco
#define FGDN_CB 16      // colonne dello stato per blocco CUDA
#define FGDN_SPT 128    // thread per blocco CUDA

// A: matrice della fase 1 ([C][K]: w nel forward, kd nel backward)
// Bm: matrice della fase 2 ([C][K]: kd nel forward, w nel backward)
// X: u (forward) / dv_new esterno (backward)        E: dSst (solo backward, può essere nullptr)
// init: s0 / ds_fin (può essere nullptr)            Y: v_new / dvt
// SS: Sst / dSnext                                  fin: s_fin / ds0 (può essere nullptr)
// TM: tipo dei tensori grandi (float oppure bf16). Lo stato S e tutti i conti restano in float32.
__device__ __forceinline__ float flashgdn_ld(float x) { return x; }
__device__ __forceinline__ float flashgdn_ld(__nv_bfloat16 x) { return __bfloat162float(x); }
template <class T> __device__ __forceinline__ T flashgdn_to(float x);
template <> __device__ __forceinline__ float flashgdn_to<float>(float x) { return x; }
template <> __device__ __forceinline__ __nv_bfloat16 flashgdn_to<__nv_bfloat16>(float x) { return __float2bfloat16(x); }
// 4 valori consecutivi da memoria condivisa → float4
__device__ __forceinline__ float4 flashgdn_ld4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 flashgdn_ld4(const __nv_bfloat16* p) {
    const uint2 r = *reinterpret_cast<const uint2*>(p);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

// FGDN_AMPERE: istruzioni da sm_80 in su (cp.async, mma.sync bf16, wmma TF32). Sulle GPU più vecchie
// (es. T4, sm_75) si compila una versione semplice: copie sincrone e solo la modalità fp32.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define FGDN_AMPERE 1
#else
#define FGDN_AMPERE 0
#endif

__device__ __forceinline__ void flashgdn_cp16(void* smem, const void* gmem) {
#if FGDN_AMPERE
    const unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(gmem));
#else
    *reinterpret_cast<int4*>(smem) = *reinterpret_cast<const int4*>(gmem);     // copia sincrona
#endif
}
__device__ __forceinline__ void flashgdn_cp_commit() {
#if FGDN_AMPERE
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void flashgdn_cp_wait() {
#if FGDN_AMPERE
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

// carica una matrice [C][K] del blocco di token in memoria condivisa [C][64] (zeri oltre K).
// K = 64: copia ASINCRONA (cp.async, 16 byte alla volta) → la GPU la fa mentre i thread calcolano.
template <class TM>
__device__ __forceinline__ void flashgdn_load_mat(TM* dst, const TM* src, int K, int t) {
    if (K == FGDN_C) {
        constexpr int E = 16 / sizeof(TM);
        for (int q = t; q < FGDN_C * FGDN_C / E; q += FGDN_SPT) flashgdn_cp16(dst + E * q, src + E * q);
        flashgdn_cp_commit();
    } else {
        for (int idx = t; idx < FGDN_C * FGDN_C; idx += FGDN_SPT) {
            const int c = idx / FGDN_C, i = idx % FGDN_C;
            dst[idx] = i < K ? src[c * K + i] : flashgdn_to<TM>(0.0f);
        }
    }
}

template <bool BWD, class TM>
__global__ void __launch_bounds__(FGDN_SPT) statepass_kernel(
    const TM* __restrict__ A, const TM* __restrict__ Bm, const float* __restrict__ last,
    const TM* __restrict__ X, const TM* __restrict__ E, const float* __restrict__ init,
    TM* __restrict__ Y, TM* __restrict__ SS, float* __restrict__ fin,
    int N, int K, int V, const int* __restrict__ sid)
{
    // sid (opzionale, sequenze impacchettate): sid[n] = indice della sequenza del blocco di token n.
    // Ogni sequenza inizia su un confine di blocco; init/fin sono [n_seq·BH, K, V] (sequenza s, testa bh → s·BH + bh).
    // Al cambio di sequenza si salva lo stato (fin) e si riparte da init di quella nuova; nel backward è lo stesso
    // con i gradienti (init = dS_fin, fin = dS0) e le sequenze percorse al contrario.
    const size_t BHn = gridDim.y;
    // griglia (colonne, BH): i blocchi della STESSA testa sono vicini nell'ordine di lancio, quindi girano
    // insieme e w/kd di quel blocco di token arrivano dalla cache L2 invece che dalla DRAM 8 volte
    const int bh = blockIdx.y, j0 = blockIdx.x * FGDN_CB, t = threadIdx.x;
    const int jj = t % FGDN_CB, grp = t / FGDN_CB;          // grp: 0..7 → righe grp*8 .. grp*8+7
    const int j = j0 + jj;
    const bool act = j < V;
    const int Kp = (K + 3) & ~3;                             // le righe oltre K sono zero

    __shared__ __align__(16) TM As[FGDN_C * FGDN_C];
    __shared__ __align__(16) TM Bs[FGDN_C * FGDN_C];
    __shared__ float Ss[FGDN_C * FGDN_CB];
    __shared__ float Xs[FGDN_C * FGDN_CB];

    // X del blocco di token n: ogni thread ne porta 8 valori (righe idx/16 con idx = t + 128·q)
    auto load_x = [&](int n, float* xr) {
        const size_t blk = (size_t)bh * N + n;
#pragma unroll
        for (int q = 0; q < 8; q++) {
            const int idx = t + FGDN_SPT * q, r = idx / FGDN_CB, c2 = j0 + idx % FGDN_CB;
            xr[q] = c2 < V ? flashgdn_ld(X[(blk * FGDN_C + r) * V + c2]) : 0.0f;
        }
    };

    for (int idx = t; idx < FGDN_C * FGDN_CB; idx += FGDN_SPT) {
        const int i = idx / FGDN_CB, c2 = j0 + idx % FGDN_CB;
        const size_t s0i = sid != nullptr ? sid[BWD ? N - 1 : 0] : 0;
        Ss[idx] = (init != nullptr && i < K && c2 < V) ? init[((s0i * BHn + bh) * K + i) * V + c2] : 0.0f;
    }
    float xr[8];
    {
        const int n0 = BWD ? N - 1 : 0;
        flashgdn_load_mat(As, A + (size_t)(bh * N + n0) * FGDN_C * K, K, t);
        load_x(n0, xr);
#pragma unroll
        for (int q = 0; q < 8; q++) Xs[t + FGDN_SPT * q] = xr[q];
    }

    for (int step = 0; step < N; step++) {
        const int n = BWD ? N - 1 - step : step;
        const size_t blk = (size_t)bh * N + n;
        flashgdn_cp_wait();
        __syncthreads();                                     // As e Xs del blocco n pronti, Ss aggiornato
        if (sid != nullptr && step > 0) {                    // cambio di sequenza
            const int sp = sid[BWD ? n + 1 : n - 1], sc = sid[n];
            if (sp != sc) {
                for (int idx = t; idx < FGDN_C * FGDN_CB; idx += FGDN_SPT) {
                    const int i = idx / FGDN_CB, c2 = j0 + idx % FGDN_CB;
                    if (i < K && c2 < V) {
                        if (fin != nullptr) fin[(((size_t)sp * BHn + bh) * K + i) * V + c2] = Ss[idx];
                        Ss[idx] = init != nullptr ? init[(((size_t)sc * BHn + bh) * K + i) * V + c2] : 0.0f;
                    }
                }
                __syncthreads();
            }
        }

        flashgdn_load_mat(Bs, Bm + blk * FGDN_C * K, K, t);      // arriva mentre si fa la fase 1
        float e[8];
        if (BWD) {
#pragma unroll
            for (int m = 0; m < 8; m++) {
                const int i = grp * 8 + m;
                e[m] = (E != nullptr && act && i < K) ? flashgdn_ld(E[(blk * K + i) * V + j]) : 0.0f;
            }
        }
        for (int idx = t; idx < FGDN_C * FGDN_CB; idx += FGDN_SPT) {
            const int r = idx / FGDN_CB, c2 = j0 + idx % FGDN_CB;
            if (r < K && c2 < V) SS[(blk * K + r) * V + c2] = flashgdn_to<TM>(Ss[idx]);   // stato all'inizio del blocco
        }

        // fase 1: X[c][j] ∓= Σ_i A[c][i] S[i][j]     (c = grp*8 + m; A letta 4 alla volta)
        float acc[8];
#pragma unroll
        for (int m = 0; m < 8; m++) acc[m] = 0.0f;
        for (int i = 0; i < Kp; i += 4) {
            const float s0 = Ss[(i + 0) * FGDN_CB + jj], s1 = Ss[(i + 1) * FGDN_CB + jj];
            const float s2 = Ss[(i + 2) * FGDN_CB + jj], s3 = Ss[(i + 3) * FGDN_CB + jj];
#pragma unroll
            for (int m = 0; m < 8; m++) {
                const float4 a = flashgdn_ld4(As + (grp * 8 + m) * FGDN_C + i);
                acc[m] += a.x * s0 + a.y * s1 + a.z * s2 + a.w * s3;
            }
        }
#pragma unroll
        for (int m = 0; m < 8; m++) {
            float& x = Xs[(grp * 8 + m) * FGDN_CB + jj];
            x = BWD ? x + acc[m] : x - acc[m];
        }
        flashgdn_cp_wait();
        __syncthreads();                                     // Xs completo, Bs arrivato, As libero

        const bool more = step + 1 < N;
        if (more) {                                          // il blocco successivo arriva durante la fase 2
            const int nn = BWD ? n - 1 : n + 1;
            flashgdn_load_mat(As, A + (size_t)(bh * N + nn) * FGDN_C * K, K, t);
            load_x(nn, xr);
        }
        for (int idx = t; idx < FGDN_C * FGDN_CB; idx += FGDN_SPT) {
            const int c = idx / FGDN_CB, c2 = j0 + idx % FGDN_CB;
            if (c2 < V) Y[(blk * FGDN_C + c) * V + c2] = flashgdn_to<TM>(Xs[idx]);
        }

        // fase 2: S[i][j] = last·S ± Σ_c B[c][i] X[c][j]   (i = grp*8 + m; B letta 8 alla volta)
#pragma unroll
        for (int m = 0; m < 8; m++) acc[m] = 0.0f;
#pragma unroll 4
        for (int c = 0; c < FGDN_C; c++) {
            const float x = Xs[c * FGDN_CB + jj];
            const float4 b0 = flashgdn_ld4(Bs + c * FGDN_C + grp * 8), b1 = flashgdn_ld4(Bs + c * FGDN_C + grp * 8 + 4);
            acc[0] += b0.x * x; acc[1] += b0.y * x; acc[2] += b0.z * x; acc[3] += b0.w * x;
            acc[4] += b1.x * x; acc[5] += b1.y * x; acc[6] += b1.z * x; acc[7] += b1.w * x;
        }
        const float lst = last[blk];
#pragma unroll
        for (int m = 0; m < 8; m++) {
            const int i = grp * 8 + m;
            if (i < K) {
                float& s = Ss[i * FGDN_CB + jj];
                s = BWD ? lst * s + e[m] - acc[m] : lst * s + acc[m];
            }
        }
        __syncthreads();                                     // tutti hanno finito di leggere Xs
        if (more) {
#pragma unroll
            for (int q = 0; q < 8; q++) Xs[t + FGDN_SPT * q] = xr[q];
        }
    }

    __syncthreads();
    if (fin != nullptr) {
        for (int idx = t; idx < FGDN_C * FGDN_CB; idx += FGDN_SPT) {
            const int i = idx / FGDN_CB, c2 = j0 + idx % FGDN_CB;
            const size_t sl = sid != nullptr ? sid[BWD ? 0 : N - 1] : 0;
            if (i < K && c2 < V) fin[((sl * BHn + bh) * K + i) * V + c2] = Ss[idx];
        }
    }
}

// K fino a 64 (una riga di stato per ciascuno degli 8×8 slot), V qualsiasi
inline bool statepass_ok(int K, int V) { return K <= 64 && V >= 1; }

template <class TM>
inline bool statepass_fwd_launch(const TM* u, const TM* w, const TM* kd, const float* last, const float* s0,
                                 TM* vnew, TM* sst, float* s_fin, int BH, int N, int K, int V, cudaStream_t st,
                                 const int* sid = nullptr) {
    if (!statepass_ok(K, V)) return false;
    const dim3 grid((V + FGDN_CB - 1) / FGDN_CB, BH);
    statepass_kernel<false, TM><<<grid, FGDN_SPT, 0, st>>>(w, kd, last, u, nullptr, s0, vnew, sst, s_fin, N, K, V, sid);
    return true;
}

template <class TM>
inline bool statepass_bwd_launch(const TM* w, const TM* kd, const float* last, const TM* dvext,
                                 const TM* dsst, const float* ds_fin, TM* dvt, TM* dsnext, float* ds0,
                                 int BH, int N, int K, int V, cudaStream_t st, const int* sid = nullptr) {
    if (!statepass_ok(K, V)) return false;
    const dim3 grid((V + FGDN_CB - 1) / FGDN_CB, BH);
    statepass_kernel<true, TM><<<grid, FGDN_SPT, 0, st>>>(kd, w, last, dvext, dsst, ds_fin, dvt, dsnext, ds0, N, K, V, sid);
    return true;
}
