// flashgdn_fused.cuh — forma a blocchi con le parti PARALLELE fuse in kernel nostri (niente tensori intermedi
// grandi, niente trasposizioni/pad in PyTorch). Un blocco CUDA per (blocco di 64 token, batch·testa).
//
// Notazione per un blocco di C = 64 token (q già moltiplicato per scale):
//   γ = cumsum(g)   L_ij = e^(γi−γj)   G = k kᵀ
//   A_ij = −β_i G_ij L_ij (i > j)      T = (I − A)⁻¹
//   u = T diag(β) v     w = T diag(β e^γ) k     kd = k e^(γ_last − γ)    last = e^γ_last
//   attn_ij = (q kᵀ)_ij L_ij (i ≥ j)    q_dec = q e^γ     o = q_dec·Sst + attn·v_new
//
// FORWARD:  F1 prep_fwd → statepass (flashgdn_chunk.cuh) → F2 out_fwd
// BACKWARD: B1a out_bwd_a, B1b out_bwd_b → statepass bwd → B2a1 prep_bwd_a, B2a2 prep_bwd_v → B2b prep_bwd_b
//           in modalità bf16: out_bwd_ab (B1 fuso) → statepass_tc bwd → prep_bwd3 (B2 fuso): 3 kernel invece di 6
// Le formule sono verificate in doppia precisione contro l'autograd (errore 1e-15).
//
// Moltiplicazioni tra matrici: in memoria condivisa, con i tensor core in TF32 (TC = true, come fla)
// oppure in fp32 normale (TC = false, per controllare la correttezza).
// Requisiti: K = 64, V multiplo di 32. q, k, v (e dO) in float, bf16 o fp16, tutti dello stesso tipo;
// o, dq, dk, dv escono nello stesso tipo; β e g in float. Gli intermedi (u, w, T, attn, Sst, ...) sono bf16
// con i tensor core (come fla) e float in modalità fp32; i conti dentro i kernel sono sempre in float32.
#pragma once
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>

#define FZ_C 64
#define FZ_NT 256

namespace flashgdn_fz {
using namespace nvcuda;

// due float → due bf16 in un registro da 32 bit (il primo nei 16 bit bassi), come vuole mma.sync
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}
// tensor core bf16: D[16×8] += A[16×16] · B[16×8], accumulo in float32
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, const uint32_t* b) {
#if !FGDN_AMPERE
    __trap();                                       // mai usato sotto sm_80: lì la modalità è sempre fp32
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// posizione degli elementi del tile di uscita di un warp (stessa mappa di mm<2> / mma_acc):
//   c[n][e] è l'elemento (row(e), col(n, e)) di D
template <int NC>
struct FragPos {
    int r0, cb, g, q;
    __device__ FragPos() {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        g = lane >> 2; q = lane & 3; r0 = (warp & 3) * 16; cb = (warp >> 2) * (NC / 2);
    }
    __device__ int row(int e) const { return r0 + g + ((e >> 1) << 3); }
    __device__ int col(int n, int e) const { return cb + n * 8 + 2 * q + (e & 1); }
};

// c[NC/16][4] += opA·opB per il tile del warp, sui tensor core bf16, SENZA __syncthreads (gli accumulatori
// restano nei registri: si possono sommare più prodotti, anche tra iterazioni di un ciclo).
// 8 warp: warp w fa le righe (w%4)·16 .. +16 e NC/2 colonne a partire da (w/4)·NC/2, cioè NC/16 tile 16×8.
// Il frammento di A si carica una volta per passo k e serve a tutti i tile del warp.
// Layout dei frammenti (PTX ISA, mma.m16n8k16): g = lane/4, q = lane%4
//   A: (g, 2q..2q+1) (g+8, 2q..) (g, 8+2q..) (g+8, 8+2q..)   B: (2q..2q+1, g) (8+2q.., g)   C: (g, 2q..) (g+8, 2q..)
template <bool TA, bool TB, int NC, class EA = float, class EB = float>
__device__ __forceinline__ void mma_acc(const EA* A, int lda, const EB* B, int ldb, int Kd, float (&c)[NC / 16][4]) {
    constexpr int NPW = NC / 16;
    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31, g = lane >> 2, q = lane & 3;
    const int r0 = (warp & 3) * 16, cb = (warp >> 2) * (NC / 2);
    auto pa = [&](int i, int k) -> uint32_t {                    // opA(i,k), opA(i,k+1)
        if constexpr (std::is_same_v<EA, float>) {
            if constexpr (!TA) { const float2 v = *reinterpret_cast<const float2*>(A + i * lda + k); return pack_bf16(v.x, v.y); }
            else return pack_bf16(A[k * lda + i], A[(k + 1) * lda + i]);
        } else {
            if constexpr (!TA) return *reinterpret_cast<const uint32_t*>(A + i * lda + k);
            else { __nv_bfloat162 h; h.x = A[k * lda + i]; h.y = A[(k + 1) * lda + i]; return *reinterpret_cast<uint32_t*>(&h); }
        }
    };
    auto pb = [&](int k, int j) -> uint32_t {                    // opB(k,j), opB(k+1,j)
        if constexpr (std::is_same_v<EB, float>) {
            if constexpr (TB) { const float2 v = *reinterpret_cast<const float2*>(B + j * ldb + k); return pack_bf16(v.x, v.y); }
            else return pack_bf16(B[k * ldb + j], B[(k + 1) * ldb + j]);
        } else {
            if constexpr (TB) return *reinterpret_cast<const uint32_t*>(B + j * ldb + k);
            else { __nv_bfloat162 h; h.x = B[k * ldb + j]; h.y = B[(k + 1) * ldb + j]; return *reinterpret_cast<uint32_t*>(&h); }
        }
    };
    for (int k0 = 0; k0 < Kd; k0 += 16) {
        uint32_t a[4];
        a[0] = pa(r0 + g, k0 + 2 * q);
        a[1] = pa(r0 + g + 8, k0 + 2 * q);
        a[2] = pa(r0 + g, k0 + 8 + 2 * q);
        a[3] = pa(r0 + g + 8, k0 + 8 + 2 * q);
#pragma unroll
        for (int n = 0; n < NPW; n++) {
            const int j = cb + n * 8 + g;
            uint32_t bb[2] = {pb(k0 + 2 * q, j), pb(k0 + 8 + 2 * q, j)};
            mma_bf16(c[n], a, bb);
        }
    }
}

// D[64][NC] (= oppure +=) opA[64][Kd] · opB[Kd][NC]
// opA(i,k) = TA ? A[k*lda+i] : A[i*lda+k]      opB(k,j) = TB ? B[j*ldb+k] : B[k*ldb+j]
// D può coincidere con A o B (si scrive solo dopo che tutti hanno letto), ma NON con acc = true.
// Contiene le __syncthreads necessarie prima della scrittura e dopo.
// TC: 0 = fp32 senza tensor core, 1 = tensor core TF32 (wmma), 2 = tensor core bf16 (mma.sync, come fla)
// D = (acc ? D : 0) + alpha · opA·opB.  Operandi bf16 (EA/EB = __nv_bfloat16) solo con TC = 2.
template <int TC, bool TA, bool TB, int NC, class EA = float, class EB = float>
__device__ __forceinline__ void mm(const EA* A, int lda, const EB* B, int ldb, float* D, int ldd, int Kd, bool acc,
                                   float alpha = 1.0f) {
    static_assert(TC == 2 || (std::is_same_v<EA, float> && std::is_same_v<EB, float>), "operandi bf16 solo con TC = 2");
    const int t = threadIdx.x;
    if constexpr (TC == 2) {
        constexpr int NPW = NC / 16;
        const int warp = t >> 5, lane = t & 31, g = lane >> 2, q = lane & 3;
        const int r0 = (warp & 3) * 16, cb = (warp >> 2) * (NC / 2);
        float c[NPW][4];
#pragma unroll
        for (int n = 0; n < NPW; n++) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.0f;
        mma_acc<TA, TB, NC, EA, EB>(A, lda, B, ldb, Kd, c);
        __syncthreads();
#pragma unroll
        for (int n = 0; n < NPW; n++) {
            const int col = cb + n * 8 + 2 * q;
            float2* d0 = reinterpret_cast<float2*>(D + (r0 + g) * ldd + col);
            float2* d1 = reinterpret_cast<float2*>(D + (r0 + g + 8) * ldd + col);
            float2 x = acc ? *d0 : make_float2(0.0f, 0.0f), y = acc ? *d1 : make_float2(0.0f, 0.0f);
            x.x += alpha * c[n][0]; x.y += alpha * c[n][1]; y.x += alpha * c[n][2]; y.y += alpha * c[n][3];
            *d0 = x; *d1 = y;
        }
        __syncthreads();
    } else if constexpr (TC == 1) {
#if !FGDN_AMPERE
        __trap();
#else
        constexpr int TJ = NC / 16, NTILE = 4 * TJ, MT = (NTILE + 7) / 8;
        const int warp = t / 32;
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> cf[MT];
#pragma unroll
        for (int r = 0; r < MT; r++) {
            const int id = warp + 8 * r;
            if (id < NTILE) {
                const int ti = id / TJ, tj = id % TJ;
                wmma::fill_fragment(cf[r], 0.0f);
                for (int kk = 0; kk < Kd; kk += 8) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32,
                                   std::conditional_t<TA, wmma::col_major, wmma::row_major>> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32,
                                   std::conditional_t<TB, wmma::col_major, wmma::row_major>> bf;
                    const float* ap = TA ? A + kk * lda + ti * 16 : A + ti * 16 * lda + kk;
                    const float* bp = TB ? B + tj * 16 * ldb + kk : B + kk * ldb + tj * 16;
                    wmma::load_matrix_sync(af, ap, lda);
                    wmma::load_matrix_sync(bf, bp, ldb);
#pragma unroll
                    for (int e = 0; e < af.num_elements; e++) af.x[e] = wmma::__float_to_tf32(af.x[e]);
#pragma unroll
                    for (int e = 0; e < bf.num_elements; e++) bf.x[e] = wmma::__float_to_tf32(bf.x[e]);
                    wmma::mma_sync(cf[r], af, bf, cf[r]);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < MT; r++) {
            const int id = warp + 8 * r;
            if (id < NTILE) {
                const int ti = id / TJ, tj = id % TJ;
                wmma::fragment<wmma::accumulator, 16, 16, 8, float> df;
                if (acc) wmma::load_matrix_sync(df, D + ti * 16 * ldd + tj * 16, ldd, wmma::mem_row_major);
                else wmma::fill_fragment(df, 0.0f);
#pragma unroll
                for (int e = 0; e < df.num_elements; e++) df.x[e] += alpha * cf[r].x[e];
                wmma::store_matrix_sync(D + ti * 16 * ldd + tj * 16, df, ldd, wmma::mem_row_major);
            }
        }
        __syncthreads();
#endif
    } else {
        constexpr int CJ = NC / 4, NMT = 16 * CJ;              // micro-blocchi 4×4, al più uno per thread
        const bool has = t < NMT;
        const int r0 = (t / CJ) * 4, c0 = (t % CJ) * 4;
        float a4[4][4] = {};
        if (has) {
            for (int k = 0; k < Kd; k++) {
                float a[4], b[4];
#pragma unroll
                for (int r = 0; r < 4; r++) a[r] = TA ? A[k * lda + r0 + r] : A[(r0 + r) * lda + k];
#pragma unroll
                for (int c = 0; c < 4; c++) b[c] = TB ? B[(c0 + c) * ldb + k] : B[k * ldb + c0 + c];
#pragma unroll
                for (int r = 0; r < 4; r++)
#pragma unroll
                    for (int c = 0; c < 4; c++) a4[r][c] += a[r] * b[c];
            }
        }
        __syncthreads();
        if (has) {
#pragma unroll
            for (int r = 0; r < 4; r++)
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    float& d = D[(r0 + r) * ldd + c0 + c];
                    d = acc ? d + alpha * a4[r][c] : alpha * a4[r][c];
                }
        }
        __syncthreads();
    }
}

// out[i] += Σ_{j<W} f(i, j)   (i < 64). Un warp per riga, lane = colonna: righe consecutive nei banchi.
// Si somma con atomicAdd in memoria condivisa, quindi più riduzioni sullo stesso out non si pestano i piedi.
template <int W, class F>
__device__ __forceinline__ void rowsum_add(float* out, F f) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int i = warp; i < FZ_C; i += FZ_NT / 32) {
        float a = 0.0f;
        for (int j = lane; j < W; j += 32) a += f(i, j);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) atomicAdd(&out[i], a);
    }
}
// out[j] += Σ_{i<64} f(i, j)   (j < 64): thread consecutivi su colonne consecutive, 4 parti di righe
template <class F>
__device__ __forceinline__ void colsum_add(float* out, F f) {
    const int j = threadIdx.x % FZ_C, part = threadIdx.x / FZ_C;
    float a = 0.0f;
    for (int i = part; i < FZ_C; i += FZ_NT / FZ_C) a += f(i, j);
    atomicAdd(&out[j], a);
}
__device__ __forceinline__ float block_sum(float x, float* red8) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red8[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < FZ_NT / 32; w++) s += red8[w];
    return s;
}

// geometria: blocco di token n, testa bh = b·H + h; i tensori "originali" sono [B, T, H, D]
struct Geo {
    int n, bh, b, h, T, H, N;
    __device__ Geo(int T_, int H_, int N_) : n(blockIdx.x), bh(blockIdx.y), b(blockIdx.y / H_), h(blockIdx.y % H_), T(T_), H(H_), N(N_) {}
    __device__ bool valid(int c) const { return n * FZ_C + c < T; }
    __device__ size_t row(int c) const { return ((size_t)b * T + n * FZ_C + c) * H + h; }     // riga in [B,T,H]
    __device__ size_t blk() const { return (size_t)bh * N + n; }                               // [BH,N]
};

// tipi degli input "originali" (q, k, v, dO) e delle loro uscite (o, dq, dk, dv): float, bf16 o fp16
__device__ __forceinline__ float ldv(float x) { return x; }
__device__ __forceinline__ float ldv(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float ldv(__half x) { return __half2float(x); }
template <class T> __device__ __forceinline__ T cvt(float x);
template <> __device__ __forceinline__ float cvt<float>(float x) { return x; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt<__nv_bfloat16>(float x) { return __float2bfloat16(x); }
template <> __device__ __forceinline__ __half cvt<__half>(float x) { return __float2half(x); }

// dst[c][j] = src_orig[riga c][col0 + j] · mul   (0 oltre T)
template <class TI>
__device__ __forceinline__ void ld_orig(float* dst, int ldd, const TI* src, int D, const Geo& g, int col0, int ncols,
                                        float mul = 1.0f) {
    for (int idx = threadIdx.x; idx < FZ_C * ncols; idx += FZ_NT) {
        const int c = idx / ncols, j = idx % ncols;
        dst[c * ldd + j] = g.valid(c) ? ldv(src[g.row(c) * D + col0 + j]) * mul : 0.0f;
    }
}
template <class TI>
__device__ __forceinline__ void st_orig(TI* dst, int D, const float* src, int lds, const Geo& g, int col0, int ncols,
                                        float mul = 1.0f) {
    for (int idx = threadIdx.x; idx < FZ_C * ncols; idx += FZ_NT) {
        const int c = idx / ncols, j = idx % ncols;
        if (g.valid(c)) dst[g.row(c) * D + col0 + j] = cvt<TI>(src[c * lds + j] * mul);
    }
}
// tensori "a blocchi" [BH, N, R=64, D]: base del blocco = ptr + blk·64·D
template <class TM>
__device__ __forceinline__ void ld_ch(float* dst, int ldd, const TM* src, int D, const Geo& g, int col0, int ncols) {
    const TM* s = src + g.blk() * FZ_C * D;
    for (int idx = threadIdx.x; idx < FZ_C * ncols; idx += FZ_NT) {
        const int c = idx / ncols, j = idx % ncols;
        dst[c * ldd + j] = ldv(s[(size_t)c * D + col0 + j]);
    }
}
template <class TM>
__device__ __forceinline__ void st_ch(TM* dst, int D, const float* src, int lds, const Geo& g, int col0, int ncols,
                                      float mul = 1.0f) {
    TM* d = dst + g.blk() * FZ_C * D;
    for (int idx = threadIdx.x; idx < FZ_C * ncols; idx += FZ_NT) {
        const int c = idx / ncols, j = idx % ncols;
        d[(size_t)c * D + col0 + j] = cvt<TM>(src[c * lds + j] * mul);
    }
}
// γ del blocco (cumsum di g, 0 oltre T)
__device__ __forceinline__ void load_gamma(float* gc, const float* g_in, const Geo& g) {
    if (threadIdx.x < FZ_C) gc[threadIdx.x] = g.valid(threadIdx.x) ? g_in[g.row(threadIdx.x)] : 0.0f;
    __syncthreads();
    if (threadIdx.x == 0) for (int c = 1; c < FZ_C; c++) gc[c] += gc[c - 1];
    __syncthreads();
}

constexpr int TILE = FZ_C * FZ_C;     // 4096 float
// passi delle righe dei tile in memoria condivisa: +4 float rispetto alla larghezza, così le 8 righe che un warp
// legge con wmma cadono su banchi diversi (niente conflitti). Allineamenti a 32 byte rispettati.
constexpr int LP = 68, L32 = 36, L16 = 20, TILEP = FZ_C * LP;

// tipo dei tensori intermedi in memoria globale: bf16 con i tensor core (TF32 o bf16), float in modalità fp32
template <int TC> using TMt = std::conditional_t<(TC != 0), __nv_bfloat16, float>;

// ── F1: prep forward ────────────────────────────────────────────────────────────────────────────
// esce: T [BH,N,64,64], γ [BH,N,64], u [BH,N,64,V], w e kd [BH,N,64,64], last [BH,N]
template <int TC, class TI>
__global__ void __launch_bounds__(FZ_NT) prep_fwd(const TI* __restrict__ k, const TI* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g, TMt<TC>* __restrict__ Tout, float* __restrict__ gcs,
    TMt<TC>* __restrict__ u, TMt<TC>* __restrict__ w, TMt<TC>* __restrict__ kd, float* __restrict__ last,
    int T, int H, int N, int V)
{
    constexpr int L = LP;
    extern __shared__ __align__(32) float sm[];
    float *KS = sm, *TS = sm + TILEP, *XS = sm + 2 * TILEP, *red = XS + FZ_C * L32, *gc = red + 256, *bt = gc + FZ_C;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    if (t < FZ_C) bt[t] = G.valid(t) ? beta[G.row(t)] : 0.0f;
    load_gamma(gc, g, G);
    ld_orig(KS, L, k, FZ_C, G, 0, FZ_C);
    __syncthreads();

    mm<TC, false, true, 64>(KS, L, KS, L, TS, L, FZ_C, false);                      // G = k kᵀ
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int i = idx / FZ_C, j = idx % FZ_C;
        TS[i * L + j] = i > j ? -bt[i] * TS[i * L + j] * __expf(gc[i] - gc[j]) : 0.0f;   // A
    }
    __syncthreads();

    // T = (I − A)⁻¹ A BLOCCHI 16×16:
    //  1) i 4 blocchi diagonali T_dd = (I − A_dd)⁻¹: una colonna per thread (64 thread), tutta in registri
    //  2) righe di blocchi i = 1..3:  T_ij = T_ii · Σ_{k=j}^{i−1} A_ik T_kj     (6 __syncthreads invece di 126)
    {
        const int d = t / 16, c = t % 16;
        float tc[16];
        if (t < 64) {
#pragma unroll
            for (int i = 0; i < 16; i++) {
                float s = (i == c) ? 1.0f : 0.0f;
#pragma unroll
                for (int j = 0; j < i; j++) s += TS[(16 * d + i) * L + 16 * d + j] * tc[j];
                tc[i] = s;
            }
        }
        __syncthreads();
        if (t < 64) {
#pragma unroll
            for (int i = 0; i < 16; i++) TS[(16 * d + i) * L + 16 * d + c] = tc[i];
        }
        __syncthreads();
    }
    {
        float* Mt = XS;                                      // 3 blocchi 16×16 temporanei (XS è libero)
        const int r = t / 16, cc = t % 16;
        for (int bi = 1; bi < 4; bi++) {
            for (int bj = 0; bj < bi; bj++) {
                float s = 0.0f;
                for (int kk = 16 * bj; kk < 16 * bi; kk++) s += TS[(16 * bi + r) * L + kk] * TS[kk * L + 16 * bj + cc];
                Mt[bj * 256 + r * 16 + cc] = s;
            }
            __syncthreads();
            for (int bj = 0; bj < bi; bj++) {
                float s = 0.0f;
#pragma unroll
                for (int x = 0; x < 16; x++) s += TS[(16 * bi + r) * L + 16 * bi + x] * Mt[bj * 256 + x * 16 + cc];
                TS[(16 * bi + r) * L + 16 * bj + cc] = s;
            }
            __syncthreads();
        }
    }

    st_ch(Tout, FZ_C, TS, L, G, 0, FZ_C);
    const float gl = gc[FZ_C - 1];
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int c = idx / FZ_C, j = idx % FZ_C;
        kd[G.blk() * TILE + idx] = cvt<TMt<TC>>(KS[c * L + j] * __expf(gl - gc[c]));
    }
    if (t < FZ_C) gcs[G.blk() * FZ_C + t] = gc[t];
    if (t == 0) last[G.blk()] = __expf(gl);
    __syncthreads();

    for (int idx = t; idx < TILE; idx += FZ_NT) TS[(idx / FZ_C) * L + idx % FZ_C] *= bt[idx % FZ_C];   // T diag(β)
    __syncthreads();
    for (int c0 = 0; c0 < V; c0 += 32) {
        ld_orig(XS, L32, v, V, G, c0, 32);
        __syncthreads();
        mm<TC, false, false, 32>(TS, L, XS, L32, XS, L32, FZ_C, false);              // u = T diag(β) v
        st_ch(u, V, XS, L32, G, c0, 32);
        __syncthreads();
    }
    for (int idx = t; idx < TILE; idx += FZ_NT) TS[(idx / FZ_C) * L + idx % FZ_C] *= __expf(gc[idx % FZ_C]);   // T diag(β e^γ)
    __syncthreads();
    mm<TC, false, false, 64>(TS, L, KS, L, KS, L, FZ_C, false);                     // w
    st_ch(w, FZ_C, KS, L, G, 0, FZ_C);
}

// ── F2: output forward ──────────────────────────────────────────────────────────────────────────
// o = q_dec·Sst + attn·v_new  (o in [B,T,H,V]); salva attn [BH,N,64,64] per il backward
template <int TC, class TI>
__global__ void __launch_bounds__(FZ_NT) out_fwd(const TI* __restrict__ q, const TI* __restrict__ k,
    const float* __restrict__ gcs, const TMt<TC>* __restrict__ sst, const TMt<TC>* __restrict__ vnew,
    TI* __restrict__ o, TMt<TC>* __restrict__ attn, int T, int H, int N, int V, float scale)
{
    constexpr int L = LP;
    extern __shared__ __align__(32) float sm[];
    float *QS = sm, *AT = sm + TILEP, *SB = sm + 2 * TILEP, *VB = SB + FZ_C * L16, *gc = VB + FZ_C * L16;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    if (t < FZ_C) gc[t] = gcs[G.blk() * FZ_C + t];
    ld_orig(QS, L, q, FZ_C, G, 0, FZ_C, scale);
    ld_orig(AT, L, k, FZ_C, G, 0, FZ_C);
    __syncthreads();
    mm<TC, false, true, 64>(QS, L, AT, L, AT, L, FZ_C, false);                      // q kᵀ
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int i = idx / FZ_C, j = idx % FZ_C, p = i * L + j;
        AT[p] = i >= j ? AT[p] * __expf(gc[i] - gc[j]) : 0.0f;
        QS[p] *= __expf(gc[i]);                                                      // q_dec
    }
    __syncthreads();
    st_ch(attn, FZ_C, AT, L, G, 0, FZ_C);
    for (int c0 = 0; c0 < V; c0 += 16) {
        ld_ch(SB, L16, sst, V, G, c0, 16);
        ld_ch(VB, L16, vnew, V, G, c0, 16);
        __syncthreads();
        mm<TC, false, false, 16>(QS, L, SB, L16, SB, L16, FZ_C, false);
        mm<TC, false, false, 16>(AT, L, VB, L16, SB, L16, FZ_C, true);
        st_orig(o, V, SB, L16, G, c0, 16);
        __syncthreads();
    }
}

// ── B1a: dvext = attnᵀ dO,  dSst = q_decᵀ dO ────────────────────────────────────────────────────
template <int TC, class TI>
__global__ void __launch_bounds__(FZ_NT) out_bwd_a(const TI* __restrict__ q, const float* __restrict__ gcs,
    const TMt<TC>* __restrict__ attn, const TI* __restrict__ dO, TMt<TC>* __restrict__ dvext, TMt<TC>* __restrict__ dsst,
    int T, int H, int N, int V, float scale)
{
    constexpr int L = LP;
    extern __shared__ __align__(32) float sm[];
    float *AT = sm, *QD = sm + TILEP, *DOt = sm + 2 * TILEP, *OUT = DOt + FZ_C * L16, *gc = OUT + FZ_C * L16;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    if (t < FZ_C) gc[t] = gcs[G.blk() * FZ_C + t];
    __syncthreads();
    ld_ch(AT, L, attn, FZ_C, G, 0, FZ_C);
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int c = idx / FZ_C, j = idx % FZ_C;
        QD[c * L + j] = G.valid(c) ? ldv(q[G.row(c) * FZ_C + j]) * scale * __expf(gc[c]) : 0.0f;
    }
    for (int c0 = 0; c0 < V; c0 += 16) {
        ld_orig(DOt, L16, dO, V, G, c0, 16);
        __syncthreads();
        mm<TC, true, false, 16>(AT, L, DOt, L16, OUT, L16, FZ_C, false);
        st_ch(dvext, V, OUT, L16, G, c0, 16);
        __syncthreads();
        mm<TC, true, false, 16>(QD, L, DOt, L16, OUT, L16, FZ_C, false);
        st_ch(dsst, V, OUT, L16, G, c0, 16);
        __syncthreads();
    }
}

// ── B1b: dq (finale), dk e dγ dalla parte degli output ──────────────────────────────────────────
template <int TC, class TI>
__global__ void __launch_bounds__(FZ_NT) out_bwd_b(const TI* __restrict__ q, const TI* __restrict__ k,
    const float* __restrict__ gcs, const TMt<TC>* __restrict__ attn, const TI* __restrict__ dO,
    const TMt<TC>* __restrict__ sst, const TMt<TC>* __restrict__ vnew,
    TI* __restrict__ dq, TMt<TC>* __restrict__ dkp, float* __restrict__ dgcp, int T, int H, int N, int V, float scale)
{
    extern __shared__ __align__(32) float sm[];
    float *DQD = sm, *DAT = sm + TILE, *X = sm + 2 * TILE, *gc = X + TILE, *dgc = gc + FZ_C;
    float *DOt = X, *St = X + FZ_C * L16, *Vt = X + 2 * FZ_C * L16;      // passo 20: niente conflitti
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    if (t < FZ_C) { gc[t] = gcs[G.blk() * FZ_C + t]; dgc[t] = 0.0f; }
    for (int c0 = 0; c0 < V; c0 += 16) {
        ld_orig(DOt, L16, dO, V, G, c0, 16);
        ld_ch(St, L16, sst, V, G, c0, 16);
        ld_ch(Vt, L16, vnew, V, G, c0, 16);
        __syncthreads();
        mm<TC, false, true, 64>(DOt, L16, St, L16, DQD, FZ_C, 16, c0 > 0);           // dq_dec += dO Sstᵀ
        mm<TC, false, true, 64>(DOt, L16, Vt, L16, DAT, FZ_C, 16, c0 > 0);           // dattn  += dO v_newᵀ
    }
    ld_ch(X, FZ_C, attn, FZ_C, G, 0, FZ_C);
    __syncthreads();
    rowsum_add<FZ_C>(dgc, [&](int i, int j) { return DAT[i * FZ_C + j] * X[i * FZ_C + j]; });
    colsum_add(dgc, [&](int i, int j) { return -DAT[i * FZ_C + j] * X[i * FZ_C + j]; });
    __syncthreads();
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int i = idx / FZ_C, j = idx % FZ_C;
        DAT[idx] = i >= j ? DAT[idx] * __expf(gc[i] - gc[j]) : 0.0f;                // d(q kᵀ)
    }
    ld_orig(X, FZ_C, q, FZ_C, G, 0, FZ_C, scale);
    __syncthreads();
    rowsum_add<FZ_C>(dgc, [&](int i, int j) { return DQD[i * FZ_C + j] * X[i * FZ_C + j] * __expf(gc[i]); });
    __syncthreads();
    for (int idx = t; idx < TILE; idx += FZ_NT) DQD[idx] *= __expf(gc[idx / FZ_C]);
    __syncthreads();
    mm<TC, true, false, 64>(DAT, FZ_C, X, FZ_C, X, FZ_C, FZ_C, false);             // dk = d(qkᵀ)ᵀ q
    st_ch(dkp, FZ_C, X, FZ_C, G, 0, FZ_C);
    __syncthreads();
    ld_orig(X, FZ_C, k, FZ_C, G, 0, FZ_C);
    __syncthreads();
    mm<TC, false, false, 64>(DAT, FZ_C, X, FZ_C, DQD, FZ_C, FZ_C, true);           // dq = dq_dec e^γ + d(qkᵀ) k
    st_orig(dq, FZ_C, DQD, FZ_C, G, 0, FZ_C, scale);
    if (t < FZ_C) dgcp[G.blk() * FZ_C + t] = dgc[t];
}

// ── B2a1: dw = −dvt Sstᵀ,  dkd = v_new dSnextᵀ,  dlast = Σ dSnext ⊙ Sst ────────────────────────────
template <int TC>
__global__ void __launch_bounds__(FZ_NT) prep_bwd_a(const TMt<TC>* __restrict__ dvt, const TMt<TC>* __restrict__ sst,
    const TMt<TC>* __restrict__ vnew, const TMt<TC>* __restrict__ dsnext,
    TMt<TC>* __restrict__ dw, TMt<TC>* __restrict__ dkd, float* __restrict__ dlast, int T, int H, int N, int V)
{
    constexpr int L = LP;
    extern __shared__ __align__(32) float sm[];
    float *DW = sm, *DKD = sm + TILEP, *P1 = sm + 2 * TILEP, *P2 = P1 + FZ_C * L16, *red = P2 + FZ_C * L16;
    const Geo G(T, H, N);
    // passata 1: dw += dvt Sstᵀ
    for (int c0 = 0; c0 < V; c0 += 16) {
        ld_ch(P1, L16, dvt, V, G, c0, 16);
        ld_ch(P2, L16, sst, V, G, c0, 16);
        __syncthreads();
        mm<TC, false, true, 64>(P1, L16, P2, L16, DW, L, 16, c0 > 0);
    }
    // passata 2: dkd += v_new dSnextᵀ, e dlast = Σ dSnext ⊙ Sst (Sst letto direttamente da memoria globale)
    float dl = 0.0f;
    const TMt<TC>* sb = sst + G.blk() * FZ_C * V;
    for (int c0 = 0; c0 < V; c0 += 16) {
        ld_ch(P1, L16, vnew, V, G, c0, 16);
        ld_ch(P2, L16, dsnext, V, G, c0, 16);
        __syncthreads();
        for (int idx = threadIdx.x; idx < FZ_C * 16; idx += FZ_NT) {
            const int r = idx / 16, j = idx % 16;
            dl += P2[r * L16 + j] * ldv(sb[(size_t)r * V + c0 + j]);
        }
        mm<TC, false, true, 64>(P1, L16, P2, L16, DKD, L, 16, c0 > 0);
    }
    st_ch(dw, FZ_C, DW, L, G, 0, FZ_C, -1.0f);
    st_ch(dkd, FZ_C, DKD, L, G, 0, FZ_C);
    const float s = block_sum(dl, red);
    if (threadIdx.x == 0) dlast[G.blk()] = s;
}

// ── B2a2: dv (finale), dT parziale = dvt vᵀ diag(β), dβ dalla parte di u ──────────────────────────
template <int TC, class TI>
__global__ void __launch_bounds__(FZ_NT) prep_bwd_v(const TI* __restrict__ v, const float* __restrict__ beta,
    const TMt<TC>* __restrict__ Tin, const TMt<TC>* __restrict__ dvt,
    TI* __restrict__ dv, TMt<TC>* __restrict__ dTout, float* __restrict__ dbv, int T, int H, int N, int V)
{
    extern __shared__ __align__(32) float sm[];
    float *TS = sm, *DT = sm + TILE, *A1 = sm + 2 * TILE, *V1 = A1 + FZ_C * L16, *Y = V1 + FZ_C * L16,
          *bt = Y + FZ_C * L16, *db = bt + FZ_C;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    if (t < FZ_C) { bt[t] = G.valid(t) ? beta[G.row(t)] : 0.0f; db[t] = 0.0f; }
    ld_ch(TS, FZ_C, Tin, FZ_C, G, 0, FZ_C);
    for (int c0 = 0; c0 < V; c0 += 16) {
        ld_ch(A1, L16, dvt, V, G, c0, 16);
        ld_orig(V1, L16, v, V, G, c0, 16);
        __syncthreads();
        mm<TC, false, true, 64>(A1, L16, V1, L16, DT, FZ_C, 16, c0 > 0);           // dvt vᵀ
        mm<TC, true, false, 16>(TS, FZ_C, A1, L16, Y, L16, FZ_C, false);            // Tᵀ dvt
        rowsum_add<16>(db, [&](int i, int j) { return Y[i * L16 + j] * V1[i * L16 + j]; });
        __syncthreads();
        for (int idx = t; idx < FZ_C * 16; idx += FZ_NT) Y[(idx / 16) * L16 + idx % 16] *= bt[idx / 16];
        __syncthreads();
        st_orig(dv, V, Y, L16, G, c0, 16);
        __syncthreads();
    }
    for (int idx = t; idx < TILE; idx += FZ_NT) DT[idx] *= bt[idx % FZ_C];
    __syncthreads();
    st_ch(dTout, FZ_C, DT, FZ_C, G, 0, FZ_C);
    if (t < FZ_C) dbv[G.blk() * FZ_C + t] = db[t];
}

// ── B2b: dk, dβ, dg finali ──────────────────────────────────────────────────────────────────────
// 3 tile in memoria condivisa (48 KB → 2 blocchi per SM). La parte di G = k kᵀ si fa senza tenere G:
//   Q = dA ⊙ L (strettamente inferiore),  R1 = Q k,  R2 = Qᵀ (βk)
//   dk −= β R1 + R2     dβ_i −= Σ k_i·R1_i     dγ_i += −β_i Σ k_i·R1_i + Σ k_i·R2_i
template <int TC, class TI>
__global__ void __launch_bounds__(FZ_NT) prep_bwd_b(const TI* __restrict__ k, const float* __restrict__ beta,
    const float* __restrict__ gcs, const TMt<TC>* __restrict__ Tin, const TMt<TC>* __restrict__ dw_in,
    const TMt<TC>* __restrict__ dkd, const float* __restrict__ dlast, const TMt<TC>* __restrict__ dT_in,
    const TMt<TC>* __restrict__ dkp, const float* __restrict__ dgcp, const float* __restrict__ dbv,
    TI* __restrict__ dk, float* __restrict__ dbeta, float* __restrict__ dg, int T, int H, int N)
{
    extern __shared__ __align__(32) float sm[];
    float *X0 = sm, *X1 = sm + TILE, *X2 = sm + 2 * TILE;
    float *gc = sm + 3 * TILE, *bt = gc + FZ_C, *dgc = bt + FZ_C, *db = dgc + FZ_C;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    const size_t bk = G.blk();
    auto kg = [&](int i, int j) { return G.valid(i) ? ldv(k[G.row(i) * FZ_C + j]) : 0.0f; };     // k da memoria globale
    if (t < FZ_C) {
        gc[t] = gcs[bk * FZ_C + t];
        bt[t] = G.valid(t) ? beta[G.row(t)] : 0.0f;
        dgc[t] = dgcp[bk * FZ_C + t];
        db[t] = dbv[bk * FZ_C + t];
    }
    __syncthreads();
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int c = idx / FZ_C;
        X1[idx] = kg(c, idx % FZ_C) * bt[c] * __expf(gc[c]);                       // kβe
    }
    ld_ch(X0, FZ_C, dw_in, FZ_C, G, 0, FZ_C);
    ld_ch(X2, FZ_C, dT_in, FZ_C, G, 0, FZ_C);
    __syncthreads();

    mm<TC, false, true, 64>(X0, FZ_C, X1, FZ_C, X2, FZ_C, FZ_C, true);             // dT += dw kβeᵀ
    ld_ch(X1, FZ_C, Tin, FZ_C, G, 0, FZ_C);
    __syncthreads();
    mm<TC, true, false, 64>(X1, FZ_C, X0, FZ_C, X0, FZ_C, FZ_C, false);            // d(kβe) = Tᵀ dw
    rowsum_add<FZ_C>(db, [&](int i, int j) { return X0[i * FZ_C + j] * kg(i, j) * __expf(gc[i]); });
    rowsum_add<FZ_C>(dgc, [&](int i, int j) { return X0[i * FZ_C + j] * kg(i, j) * __expf(gc[i]) * bt[i]; });
    __syncthreads();
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int c = idx / FZ_C;
        X0[idx] *= bt[c] * __expf(gc[c]);                                           // X0 ora accumula dk
    }
    __syncthreads();
    mm<TC, true, false, 64>(X1, FZ_C, X2, FZ_C, X2, FZ_C, FZ_C, false);            // Tᵀ dT
    mm<TC, false, true, 64>(X2, FZ_C, X1, FZ_C, X2, FZ_C, FZ_C, false);            // dA = Tᵀ dT Tᵀ
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int i = idx / FZ_C, j = idx % FZ_C;
        X2[idx] = i > j ? X2[idx] * __expf(gc[i] - gc[j]) : 0.0f;                  // Q
        X1[idx] = kg(i, j) * bt[i];                                                 // βk
    }
    __syncthreads();
    mm<TC, true, false, 64>(X2, FZ_C, X1, FZ_C, X1, FZ_C, FZ_C, false);            // R2 = Qᵀ (βk)
    rowsum_add<FZ_C>(dgc, [&](int i, int j) { return kg(i, j) * X1[i * FZ_C + j]; });
    for (int idx = t; idx < TILE; idx += FZ_NT) X0[idx] -= X1[idx];
    __syncthreads();
    ld_orig(X1, FZ_C, k, FZ_C, G, 0, FZ_C);
    __syncthreads();
    mm<TC, false, false, 64>(X2, FZ_C, X1, FZ_C, X2, FZ_C, FZ_C, false);           // R1 = Q k
    rowsum_add<FZ_C>(db, [&](int i, int j) { return -X1[i * FZ_C + j] * X2[i * FZ_C + j]; });
    rowsum_add<FZ_C>(dgc, [&](int i, int j) { return -bt[i] * X1[i * FZ_C + j] * X2[i * FZ_C + j]; });
    for (int idx = t; idx < TILE; idx += FZ_NT) X0[idx] -= bt[idx / FZ_C] * X2[idx];
    __syncthreads();

    // kd = k e^(γ_last − γ), last = e^γ_last, e il dk dalla parte degli output
    const float gl = gc[FZ_C - 1];
    const TMt<TC>* dkdb = dkd + bk * TILE;
    const TMt<TC>* dkpb = dkp + bk * TILE;
    rowsum_add<FZ_C>(dgc, [&](int i, int j) { return -ldv(dkdb[i * FZ_C + j]) * X1[i * FZ_C + j] * __expf(gl - gc[i]); });
    float part = 0.0f;
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int c = idx / FZ_C;
        const float e = __expf(gl - gc[c]);
        const float kdv = ldv(dkdb[idx]);
        part += kdv * X1[idx] * e;
        X0[idx] += kdv * e + ldv(dkpb[idx]);
    }
    const float dgl = block_sum(part, X2) + dlast[bk] * __expf(gl);                // X2 è libero: fa da appoggio
    __syncthreads();
    if (t == 0) {
        dgc[FZ_C - 1] += dgl;
        for (int c = FZ_C - 2; c >= 0; c--) dgc[c] += dgc[c + 1];                   // cumsum al contrario
    }
    __syncthreads();
    st_orig(dk, FZ_C, X0, FZ_C, G, 0, FZ_C);
    if (t < FZ_C && G.valid(t)) { dbeta[G.row(t)] = db[t]; dg[G.row(t)] = dgc[t]; }
}

// ── versioni bf16 di B1b e B2a2: accumulatori nei REGISTRI (frammenti di mma) ──────────────────
// Lungo il ciclo su V gli accumulatori non passano mai dalla memoria condivisa: un tile in meno, quindi quelli
// che restano possono avere righe imbottite (68) senza sforare i 48 KB, e niente scritture/riletture inutili.

// somma i valori di una riga del tile del warp tra i 4 lane (q) che la condividono, poi un atomicAdd
__device__ __forceinline__ void frag_row_add(float* out, int row, float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    if ((threadIdx.x & 3) == 0) atomicAdd(&out[row], x);
}

template <class TI>
__global__ void __launch_bounds__(FZ_NT) out_bwd_b2(const TI* __restrict__ q, const TI* __restrict__ k,
    const float* __restrict__ gcs, const __nv_bfloat16* __restrict__ attn, const TI* __restrict__ dO,
    const __nv_bfloat16* __restrict__ sst, const __nv_bfloat16* __restrict__ vnew,
    TI* __restrict__ dq, __nv_bfloat16* __restrict__ dkp, float* __restrict__ dgcp, int T, int H, int N, int V, float scale)
{
    constexpr int L = LP;
    extern __shared__ __align__(32) float sm[];
    float *DAT = sm, *X = sm + TILEP, *gc = X + TILEP, *dgc = gc + FZ_C;
    float *DOt = X, *St = X + FZ_C * L16, *Vt = X + 2 * FZ_C * L16;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    const FragPos<64> fp;
    if (t < FZ_C) { gc[t] = gcs[G.blk() * FZ_C + t]; dgc[t] = 0.0f; }
    float dqd[4][4] = {}, dat[4][4] = {};
    for (int c0 = 0; c0 < V; c0 += 16) {
        ld_orig(DOt, L16, dO, V, G, c0, 16);
        ld_ch(St, L16, sst, V, G, c0, 16);
        ld_ch(Vt, L16, vnew, V, G, c0, 16);
        __syncthreads();
        mma_acc<false, true, 64>(DOt, L16, St, L16, 16, dqd);                     // dq_dec += dO Sstᵀ
        mma_acc<false, true, 64>(DOt, L16, Vt, L16, 16, dat);                     // dattn  += dO v_newᵀ
        __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) DAT[fp.row(e) * L + fp.col(n, e)] = dat[n][e];
    ld_ch(X, L, attn, FZ_C, G, 0, FZ_C);
    __syncthreads();
    rowsum_add<FZ_C>(dgc, [&](int i, int j) { return DAT[i * L + j] * X[i * L + j]; });
    colsum_add(dgc, [&](int i, int j) { return -DAT[i * L + j] * X[i * L + j]; });
    __syncthreads();
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int i = idx / FZ_C, j = idx % FZ_C, p = i * L + j;
        DAT[p] = i >= j ? DAT[p] * __expf(gc[i] - gc[j]) : 0.0f;                  // d(q kᵀ)
    }
    ld_orig(X, L, q, FZ_C, G, 0, FZ_C, scale);
    __syncthreads();
    {   // dγ_i += Σ_k dq_dec_ik q_ik e^γi, poi dq_dec ← dq_dec e^γ (tutto nei registri)
        float pr[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) pr[e >> 1] += dqd[n][e] * X[fp.row(e) * L + fp.col(n, e)];
        frag_row_add(dgc, fp.row(0), pr[0] * __expf(gc[fp.row(0)]));
        frag_row_add(dgc, fp.row(2), pr[1] * __expf(gc[fp.row(2)]));
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) dqd[n][e] *= __expf(gc[fp.row(e)]);
    }
    mm<2, true, false, 64>(DAT, L, X, L, X, L, FZ_C, false);                       // dk = d(qkᵀ)ᵀ q
    st_ch(dkp, FZ_C, X, L, G, 0, FZ_C);
    __syncthreads();
    ld_orig(X, L, k, FZ_C, G, 0, FZ_C);
    __syncthreads();
    mma_acc<false, false, 64>(DAT, L, X, L, FZ_C, dqd);                            // dq = dq_dec e^γ + d(qkᵀ) k
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int r = fp.row(e);
            if (G.valid(r)) dq[G.row(r) * FZ_C + fp.col(n, e)] = cvt<TI>(dqd[n][e] * scale);
        }
    __syncthreads();
    if (t < FZ_C) dgcp[G.blk() * FZ_C + t] = dgc[t];
}

template <class TI>
__global__ void __launch_bounds__(FZ_NT) prep_bwd_v2(const TI* __restrict__ v, const float* __restrict__ beta,
    const __nv_bfloat16* __restrict__ Tin, const __nv_bfloat16* __restrict__ dvt,
    TI* __restrict__ dv, __nv_bfloat16* __restrict__ dTout, float* __restrict__ dbv, int T, int H, int N, int V)
{
    extern __shared__ __align__(32) float sm[];
    float *TS = sm, *A1 = sm + TILEP, *V1 = A1 + FZ_C * L16, *bt = V1 + FZ_C * L16, *db = bt + FZ_C;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    const FragPos<64> fp;
    const FragPos<16> fy;
    if (t < FZ_C) { bt[t] = G.valid(t) ? beta[G.row(t)] : 0.0f; db[t] = 0.0f; }
    ld_ch(TS, LP, Tin, FZ_C, G, 0, FZ_C);
    float dt[4][4] = {};
    for (int c0 = 0; c0 < V; c0 += 16) {
        ld_ch(A1, L16, dvt, V, G, c0, 16);
        ld_orig(V1, L16, v, V, G, c0, 16);
        __syncthreads();
        mma_acc<false, true, 64>(A1, L16, V1, L16, 16, dt);                       // dT += dvt vᵀ
        float y[1][4] = {};
        mma_acc<true, false, 16>(TS, LP, A1, L16, FZ_C, y);                       // Y = Tᵀ dvt
        float pr[2] = {0.0f, 0.0f};
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int r = fy.row(e), c = fy.col(0, e);
            pr[e >> 1] += y[0][e] * V1[r * L16 + c];
            if (G.valid(r)) dv[G.row(r) * V + c0 + c] = cvt<TI>(bt[r] * y[0][e]);   // dv = β Tᵀ dvt
        }
        frag_row_add(db, fy.row(0), pr[0]);
        frag_row_add(db, fy.row(2), pr[1]);
        __syncthreads();
    }
    __nv_bfloat16* dTb = dTout + G.blk() * TILE;                                    // dT = (dvt vᵀ) diag(β)
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int c = fp.col(n, e);
            dTb[fp.row(e) * FZ_C + c] = __float2bfloat16(dt[n][e] * bt[c]);
        }
    __syncthreads();
    if (t < FZ_C) dbv[G.blk() * FZ_C + t] = db[t];
}

// B2b in bf16: solo 2 tile in memoria condivisa (righe da 68). dk, dT, R1, R2 vivono nei registri.
//   dT += dw kβeᵀ → d(kβe) = Tᵀ dw → (dw non serve più: dT va al suo posto) → dA = Tᵀ dT Tᵀ → Q = dA ⊙ L
//   R2 = Qᵀ(βk), R1 = Q k  e tutte le somme su dγ, dβ fatte dai registri
template <class TI>
__global__ void __launch_bounds__(FZ_NT) prep_bwd_b2(const TI* __restrict__ k, const float* __restrict__ beta,
    const float* __restrict__ gcs, const __nv_bfloat16* __restrict__ Tin, const __nv_bfloat16* __restrict__ dw_in,
    const __nv_bfloat16* __restrict__ dkd, const float* __restrict__ dlast, const __nv_bfloat16* __restrict__ dT_in,
    const __nv_bfloat16* __restrict__ dkp, const float* __restrict__ dgcp, const float* __restrict__ dbv,
    TI* __restrict__ dk, float* __restrict__ dbeta, float* __restrict__ dg, int T, int H, int N)
{
    constexpr int L = LP;
    extern __shared__ __align__(32) float sm[];
    float *S1 = sm, *S2 = sm + TILEP, *gc = sm + 2 * TILEP, *bt = gc + FZ_C, *dgc = bt + FZ_C, *db = dgc + FZ_C,
          *red = db + FZ_C;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    const size_t bk = G.blk();
    const FragPos<64> fp;
    auto kg = [&](int i, int j) { return G.valid(i) ? ldv(k[G.row(i) * FZ_C + j]) : 0.0f; };
    if (t < FZ_C) {
        gc[t] = gcs[bk * FZ_C + t];
        bt[t] = G.valid(t) ? beta[G.row(t)] : 0.0f;
        dgc[t] = dgcp[bk * FZ_C + t];
        db[t] = dbv[bk * FZ_C + t];
    }
    __syncthreads();
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int i = idx / FZ_C, j = idx % FZ_C;
        S1[i * L + j] = kg(i, j) * bt[i] * __expf(gc[i]);                          // kβe
    }
    ld_ch(S2, L, dw_in, FZ_C, G, 0, FZ_C);                                         // dw
    float dt[4][4];
    const __nv_bfloat16* dTb = dT_in + bk * TILE;
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) dt[n][e] = __bfloat162float(dTb[fp.row(e) * FZ_C + fp.col(n, e)]);
    __syncthreads();
    mma_acc<false, true, 64>(S2, L, S1, L, FZ_C, dt);                               // dT += dw kβeᵀ
    __syncthreads();
    ld_ch(S1, L, Tin, FZ_C, G, 0, FZ_C);                                            // T
    __syncthreads();
    float dkr[4][4] = {};
    mma_acc<true, false, 64>(S1, L, S2, L, FZ_C, dkr);                              // d(kβe) = Tᵀ dw
    __syncthreads();
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) S2[fp.row(e) * L + fp.col(n, e)] = dt[n][e];   // S2 = dT
    {   // dβ_i += Σ d(kβe)·k·e^γ,  dγ_i += Σ d(kβe)·kβe;  poi dk ← d(kβe)·β e^γ
        float pb[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int r = fp.row(e);
                pb[e >> 1] += dkr[n][e] * kg(r, fp.col(n, e)) * __expf(gc[r]);
            }
        frag_row_add(db, fp.row(0), pb[0]);
        frag_row_add(db, fp.row(2), pb[1]);
        frag_row_add(dgc, fp.row(0), pb[0] * bt[fp.row(0)]);
        frag_row_add(dgc, fp.row(2), pb[1] * bt[fp.row(2)]);
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) { const int r = fp.row(e); dkr[n][e] *= bt[r] * __expf(gc[r]); }
    }
    __syncthreads();
    mm<2, true, false, 64>(S1, L, S2, L, S2, L, FZ_C, false);                      // Tᵀ dT
    mm<2, false, true, 64>(S2, L, S1, L, S2, L, FZ_C, false);                      // dA = Tᵀ dT Tᵀ
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int i = idx / FZ_C, j = idx % FZ_C, p = i * L + j;
        S2[p] = i > j ? S2[p] * __expf(gc[i] - gc[j]) : 0.0f;                        // Q
        S1[p] = kg(i, j) * bt[i];                                                   // βk
    }
    __syncthreads();
    float rr[4][4] = {};
    mma_acc<true, false, 64>(S2, L, S1, L, FZ_C, rr);                               // R2 = Qᵀ (βk)
    {
        float pr[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                pr[e >> 1] += kg(fp.row(e), fp.col(n, e)) * rr[n][e];
                dkr[n][e] -= rr[n][e];
            }
        frag_row_add(dgc, fp.row(0), pr[0]);
        frag_row_add(dgc, fp.row(2), pr[1]);
    }
    __syncthreads();
    ld_orig(S1, L, k, FZ_C, G, 0, FZ_C);                                           // k
    __syncthreads();
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) rr[n][e] = 0.0f;
    mma_acc<false, false, 64>(S2, L, S1, L, FZ_C, rr);                              // R1 = Q k
    const float gl = gc[FZ_C - 1];
    const __nv_bfloat16* dkdb = dkd + bk * TILE;
    const __nv_bfloat16* dkpb = dkp + bk * TILE;
    float part = 0.0f;
    {
        float p1[2] = {0.0f, 0.0f}, p2[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int r = fp.row(e), c = fp.col(n, e);
                const float kv = S1[r * L + c], ee = __expf(gl - gc[r]);
                p1[e >> 1] += kv * rr[n][e];                                         // Σ k·R1
                dkr[n][e] -= bt[r] * rr[n][e];
                const float kdv = __bfloat162float(dkdb[r * FZ_C + c]);
                p2[e >> 1] += kdv * kv * ee;                                         // kd = k e^(γ_last − γ)
                dkr[n][e] += kdv * ee + __bfloat162float(dkpb[r * FZ_C + c]);
            }
        part = p2[0] + p2[1];
        frag_row_add(db, fp.row(0), -p1[0]);
        frag_row_add(db, fp.row(2), -p1[1]);
        frag_row_add(dgc, fp.row(0), -bt[fp.row(0)] * p1[0] - p2[0]);
        frag_row_add(dgc, fp.row(2), -bt[fp.row(2)] * p1[1] - p2[1]);
    }
    const float dgl = block_sum(part, red) + dlast[bk] * __expf(gl);
    __syncthreads();
    if (t == 0) {
        dgc[FZ_C - 1] += dgl;
        for (int c = FZ_C - 2; c >= 0; c--) dgc[c] += dgc[c + 1];                   // cumsum al contrario
    }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int r = fp.row(e);
            if (G.valid(r)) dk[G.row(r) * FZ_C + fp.col(n, e)] = cvt<TI>(dkr[n][e]);
        }
    if (t < FZ_C && G.valid(t)) { dbeta[G.row(t)] = db[t]; dg[G.row(t)] = dgc[t]; }
}

// ── modalità bf16: TILE DEGLI OPERANDI IN bf16 ─────────────────────────────────────────────────
// mma.sync arrotonda comunque gli operandi a bf16: tenerli già bf16 in memoria condivisa non perde niente,
// dimezza memoria e letture, e i frammenti di A/B si leggono 2 alla volta senza conversioni.
// Righe da 72 bf16 (144 byte): righe consecutive su banchi diversi. Tile su V larghi 64 → 2 passate per V = 128.
constexpr int LB = 72, TILEB = FZ_C * LB;
using bf16_t = __nv_bfloat16;

// 8 valori consecutivi (indirizzo allineato a 16 byte) → float
__device__ __forceinline__ void ld8(const float* p, float (&f)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
    f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w; f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
}
__device__ __forceinline__ void ld8(const __nv_bfloat16* p, float (&f)[8]) {
    const int4 r = *reinterpret_cast<const int4*>(p);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&r);
#pragma unroll
    for (int i = 0; i < 4; i++) { const float2 x = __bfloat1622float2(h[i]); f[2 * i] = x.x; f[2 * i + 1] = x.y; }
}
__device__ __forceinline__ void ld8(const __half* p, float (&f)[8]) {
    const int4 r = *reinterpret_cast<const int4*>(p);
    const __half2* h = reinterpret_cast<const __half2*>(&r);
#pragma unroll
    for (int i = 0; i < 4; i++) { const float2 x = __half22float2(h[i]); f[2 * i] = x.x; f[2 * i + 1] = x.y; }
}
// due valori consecutivi (indirizzo allineato a 2 elementi) nel tipo T
__device__ __forceinline__ void st2(float* p, float a, float b) { *reinterpret_cast<float2*>(p) = make_float2(a, b); }
__device__ __forceinline__ void st2(__nv_bfloat16* p, float a, float b) {
    *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(a, b);
}
__device__ __forceinline__ void st2(__half* p, float a, float b) { *reinterpret_cast<__half2*>(p) = __floats2half2_rn(a, b); }

// [B,T,H,D] → tile bf16 [64][ncols] (·mul; 0 oltre T e oltre la colonna lim). 8 elementi per lettura:
// ncols, col0, D, lim multipli di 8 e ld pari a un multiplo di 8 (16 byte).
template <class TI>
__device__ __forceinline__ void ldb_orig(bf16_t* dst, const TI* src, int D, const Geo& g, int col0, int ncols,
                                         float mul = 1.0f, int lim = 1 << 30, int ld = LB) {
    const int nv = ncols >> 3;
    for (int idx = threadIdx.x; idx < FZ_C * nv; idx += FZ_NT) {
        const int c = idx / nv, j = (idx % nv) << 3;
        int4 o = make_int4(0, 0, 0, 0);
        if (g.valid(c) && col0 + j < lim) {
            float f[8];
            ld8(src + g.row(c) * D + col0 + j, f);
            __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
            for (int i = 0; i < 4; i++) h[i] = __floats2bfloat162_rn(f[2 * i] * mul, f[2 * i + 1] * mul);
        }
        *reinterpret_cast<int4*>(dst + c * ld + j) = o;
    }
}
// [BH,N,64,D] (bf16) → tile bf16 [64][ncols] (0 oltre la colonna lim), 16 byte per lettura
__device__ __forceinline__ void ldb_ch(bf16_t* dst, const bf16_t* src, int D, const Geo& g, int col0, int ncols,
                                       int lim = 1 << 30, int ld = LB) {
    const bf16_t* s = src + g.blk() * FZ_C * D;
    const int nv = ncols >> 3;
    for (int idx = threadIdx.x; idx < FZ_C * nv; idx += FZ_NT) {
        const int c = idx / nv, j = (idx % nv) << 3;
        *reinterpret_cast<int4*>(dst + c * ld + j) =
            col0 + j < lim ? *reinterpret_cast<const int4*>(s + (size_t)c * D + col0 + j) : make_int4(0, 0, 0, 0);
    }
}
// registri (tile 64×64 del warp) → [BH,N,64,D] bf16, colonne col0.. (fino a lim), ·mul
__device__ __forceinline__ void st_frag_ch(bf16_t* dst, int D, const float (&c)[4][4], const Geo& g, int col0,
                                           float mul = 1.0f, int lim = 1 << 30) {
    const FragPos<64> fp;
    bf16_t* d = dst + g.blk() * FZ_C * D;
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int e = 0; e < 4; e += 2) {                                          // (e, e+1): colonne vicine
            const int col = col0 + fp.col(n, e);
            if (col < lim) st2(d + (size_t)fp.row(e) * D + col, c[n][e] * mul, c[n][e + 1] * mul);
        }
}
// registri → [B,T,H,D] nel tipo TI (solo righe valide)
template <class TI>
__device__ __forceinline__ void st_frag_orig(TI* dst, int D, const float (&c)[4][4], const Geo& g, int col0,
                                             float mul = 1.0f, int lim = 1 << 30) {
    const FragPos<64> fp;
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int e = 0; e < 4; e += 2) {
            const int r = fp.row(e), col = col0 + fp.col(n, e);
            if (g.valid(r) && col < lim) st2(dst + g.row(r) * D + col, c[n][e] * mul, c[n][e + 1] * mul);
        }
}
__device__ __forceinline__ void zero_frag(float (&c)[4][4]) {
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) c[n][e] = 0.0f;
}

// F1 bf16. La T si calcola in fp32 (TS); in bf16 solo gli operandi delle moltiplicazioni.
template <class TI>
__global__ void __launch_bounds__(FZ_NT) prep_fwd2(const TI* __restrict__ k, const TI* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g, bf16_t* __restrict__ Tout, float* __restrict__ gcs,
    bf16_t* __restrict__ u, bf16_t* __restrict__ w, bf16_t* __restrict__ kd, float* __restrict__ last,
    int T, int H, int N, int V)
{
    constexpr int L = LP;
    extern __shared__ __align__(32) float sm[];
    float* TS = sm;
    bf16_t *KB = reinterpret_cast<bf16_t*>(sm + TILEP), *TB = KB + TILEB, *VB = TB + TILEB;
    float *red = reinterpret_cast<float*>(VB + TILEB), *gc = red + 256, *bt = gc + FZ_C;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    const FragPos<64> fp;
    if (t < FZ_C) bt[t] = G.valid(t) ? beta[G.row(t)] : 0.0f;
    load_gamma(gc, g, G);
    ldb_orig(KB, k, FZ_C, G, 0, FZ_C);
    __syncthreads();
    {
        float a[4][4] = {};
        mma_acc<false, true, 64, bf16_t, bf16_t>(KB, LB, KB, LB, FZ_C, a);           // G = k kᵀ
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int i = fp.row(e), j = fp.col(n, e);
                TS[i * L + j] = i > j ? -bt[i] * a[n][e] * __expf(gc[i] - gc[j]) : 0.0f;   // A
            }
    }
    __syncthreads();
    {   // T = (I − A)⁻¹ a blocchi 16×16 (come prep_fwd)
        const int d = t / 16, c = t % 16;
        float tc[16];
        if (t < 64) {
#pragma unroll
            for (int i = 0; i < 16; i++) {
                float s = (i == c) ? 1.0f : 0.0f;
#pragma unroll
                for (int j = 0; j < i; j++) s += TS[(16 * d + i) * L + 16 * d + j] * tc[j];
                tc[i] = s;
            }
        }
        __syncthreads();
        if (t < 64) {
#pragma unroll
            for (int i = 0; i < 16; i++) TS[(16 * d + i) * L + 16 * d + c] = tc[i];
        }
        __syncthreads();
    }
    {
        float* Mt = reinterpret_cast<float*>(VB);                                    // 768 float temporanei
        const int r = t / 16, cc = t % 16;
        for (int bi = 1; bi < 4; bi++) {
            for (int bj = 0; bj < bi; bj++) {
                float s = 0.0f;
                for (int kk = 16 * bj; kk < 16 * bi; kk++) s += TS[(16 * bi + r) * L + kk] * TS[kk * L + 16 * bj + cc];
                Mt[bj * 256 + r * 16 + cc] = s;
            }
            __syncthreads();
            for (int bj = 0; bj < bi; bj++) {
                float s = 0.0f;
#pragma unroll
                for (int x = 0; x < 16; x++) s += TS[(16 * bi + r) * L + 16 * bi + x] * Mt[bj * 256 + x * 16 + cc];
                TS[(16 * bi + r) * L + 16 * bj + cc] = s;
            }
            __syncthreads();
        }
    }
    st_ch(Tout, FZ_C, TS, L, G, 0, FZ_C);
    const float gl = gc[FZ_C - 1];
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int i = idx / FZ_C, j = idx % FZ_C;
        kd[G.blk() * TILE + idx] = __float2bfloat16(G.valid(i) ? ldv(k[G.row(i) * FZ_C + j]) * __expf(gl - gc[i]) : 0.0f);
        TB[i * LB + j] = __float2bfloat16(TS[i * L + j] * bt[j]);                   // T diag(β)
    }
    if (t < FZ_C) gcs[G.blk() * FZ_C + t] = gc[t];
    if (t == 0) last[G.blk()] = __expf(gl);
    for (int c0 = 0; c0 < V; c0 += 64) {
        ldb_orig(VB, v, V, G, c0, 64, 1.0f, V);
        __syncthreads();
        float uc[4][4] = {};
        mma_acc<false, false, 64, bf16_t, bf16_t>(TB, LB, VB, LB, FZ_C, uc);         // u = T diag(β) v
        st_frag_ch(u, V, uc, G, c0, 1.0f, V);
        __syncthreads();
    }
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int i = idx / FZ_C, j = idx % FZ_C;
        TB[i * LB + j] = __float2bfloat16(TS[i * L + j] * bt[j] * __expf(gc[j]));  // T diag(β e^γ)
    }
    __syncthreads();
    float wc[4][4] = {};
    mma_acc<false, false, 64, bf16_t, bf16_t>(TB, LB, KB, LB, FZ_C, wc);             // w
    st_frag_ch(w, FZ_C, wc, G, 0);
}

// F2 bf16: o = q_dec·Sst + attn·v_new, attn salvato
template <class TI>
__global__ void __launch_bounds__(FZ_NT) out_fwd2(const TI* __restrict__ q, const TI* __restrict__ k,
    const float* __restrict__ gcs, const bf16_t* __restrict__ sst, const bf16_t* __restrict__ vnew,
    TI* __restrict__ o, bf16_t* __restrict__ attn, int T, int H, int N, int V, float scale)
{
    extern __shared__ __align__(32) float sm[];
    bf16_t *QB = reinterpret_cast<bf16_t*>(sm), *AB = QB + TILEB, *SB = AB + TILEB, *VB = SB + TILEB;
    float* gc = reinterpret_cast<float*>(VB + TILEB);
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    const FragPos<64> fp;
    if (t < FZ_C) gc[t] = gcs[G.blk() * FZ_C + t];
    ldb_orig(QB, q, FZ_C, G, 0, FZ_C, scale);
    ldb_orig(SB, k, FZ_C, G, 0, FZ_C);
    __syncthreads();
    {
        float at[4][4] = {};
        mma_acc<false, true, 64, bf16_t, bf16_t>(QB, LB, SB, LB, FZ_C, at);          // q kᵀ
        bf16_t* ag = attn + G.blk() * TILE;
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int i = fp.row(e), j = fp.col(n, e);
                const bf16_t x = __float2bfloat16(i >= j ? at[n][e] * __expf(gc[i] - gc[j]) : 0.0f);
                AB[i * LB + j] = x;
                ag[i * FZ_C + j] = x;
            }
    }
    __syncthreads();
    for (int idx = t; idx < TILE; idx += FZ_NT) {                                    // q_dec = q e^γ
        const int i = idx / FZ_C, j = idx % FZ_C;
        QB[i * LB + j] = __float2bfloat16(G.valid(i) ? ldv(q[G.row(i) * FZ_C + j]) * scale * __expf(gc[i]) : 0.0f);
    }
    for (int c0 = 0; c0 < V; c0 += 64) {
        ldb_ch(SB, sst, V, G, c0, 64, V);
        ldb_ch(VB, vnew, V, G, c0, 64, V);
        __syncthreads();
        float oc[4][4] = {};
        mma_acc<false, false, 64, bf16_t, bf16_t>(QB, LB, SB, LB, FZ_C, oc);
        mma_acc<false, false, 64, bf16_t, bf16_t>(AB, LB, VB, LB, FZ_C, oc);
        st_frag_orig(o, V, oc, G, c0, 1.0f, V);
        __syncthreads();
    }
}

// B1a bf16: dvext = attnᵀ dO,  dSst = q_decᵀ dO
template <class TI>
__global__ void __launch_bounds__(FZ_NT) out_bwd_a2(const TI* __restrict__ q, const float* __restrict__ gcs,
    const bf16_t* __restrict__ attn, const TI* __restrict__ dO, bf16_t* __restrict__ dvext, bf16_t* __restrict__ dsst,
    int T, int H, int N, int V, float scale)
{
    extern __shared__ __align__(32) float sm[];
    bf16_t *AB = reinterpret_cast<bf16_t*>(sm), *QB = AB + TILEB, *DB = QB + TILEB;
    float* gc = reinterpret_cast<float*>(DB + TILEB);
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    if (t < FZ_C) gc[t] = gcs[G.blk() * FZ_C + t];
    __syncthreads();
    ldb_ch(AB, attn, FZ_C, G, 0, FZ_C);
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int i = idx / FZ_C, j = idx % FZ_C;
        QB[i * LB + j] = __float2bfloat16(G.valid(i) ? ldv(q[G.row(i) * FZ_C + j]) * scale * __expf(gc[i]) : 0.0f);
    }
    for (int c0 = 0; c0 < V; c0 += 64) {
        ldb_orig(DB, dO, V, G, c0, 64, 1.0f, V);
        __syncthreads();
        float r[4][4] = {};
        mma_acc<true, false, 64, bf16_t, bf16_t>(AB, LB, DB, LB, FZ_C, r);
        st_frag_ch(dvext, V, r, G, c0, 1.0f, V);
        zero_frag(r);
        mma_acc<true, false, 64, bf16_t, bf16_t>(QB, LB, DB, LB, FZ_C, r);
        st_frag_ch(dsst, V, r, G, c0, 1.0f, V);
        __syncthreads();
    }
}

// B2a1 bf16: dw = −dvt Sstᵀ, dkd = v_new dSnextᵀ (nei registri), dlast
__global__ void __launch_bounds__(FZ_NT) prep_bwd_a2(const bf16_t* __restrict__ dvt, const bf16_t* __restrict__ sst,
    const bf16_t* __restrict__ vnew, const bf16_t* __restrict__ dsnext,
    bf16_t* __restrict__ dw, bf16_t* __restrict__ dkd, float* __restrict__ dlast, int T, int H, int N, int V)
{
    extern __shared__ __align__(32) float sm[];
    bf16_t *A1 = reinterpret_cast<bf16_t*>(sm), *S1 = A1 + TILEB, *V1 = S1 + TILEB, *D1 = V1 + TILEB;
    float* red = reinterpret_cast<float*>(D1 + TILEB);
    const Geo G(T, H, N);
    float dwr[4][4] = {}, dkr[4][4] = {}, dl = 0.0f;
    for (int c0 = 0; c0 < V; c0 += 64) {
        ldb_ch(A1, dvt, V, G, c0, 64, V);
        ldb_ch(S1, sst, V, G, c0, 64, V);
        ldb_ch(V1, vnew, V, G, c0, 64, V);
        ldb_ch(D1, dsnext, V, G, c0, 64, V);
        __syncthreads();
        for (int idx = threadIdx.x; idx < TILE; idx += FZ_NT) {
            const int p = (idx / FZ_C) * LB + idx % FZ_C;
            dl += __bfloat162float(D1[p]) * __bfloat162float(S1[p]);
        }
        mma_acc<false, true, 64, bf16_t, bf16_t>(A1, LB, S1, LB, FZ_C, dwr);
        mma_acc<false, true, 64, bf16_t, bf16_t>(V1, LB, D1, LB, FZ_C, dkr);
        __syncthreads();
    }
    st_frag_ch(dw, FZ_C, dwr, G, 0, -1.0f);
    st_frag_ch(dkd, FZ_C, dkr, G, 0);
    const float s = block_sum(dl, red);
    if (threadIdx.x == 0) dlast[G.blk()] = s;
}

// B1b bf16 v3: tile di dO, Sst, v_new in bf16 larghi 64; dattn in fp32 (serve alle somme), il resto nei registri
template <class TI>
__global__ void __launch_bounds__(FZ_NT) out_bwd_b3(const TI* __restrict__ q, const TI* __restrict__ k,
    const float* __restrict__ gcs, const bf16_t* __restrict__ attn, const TI* __restrict__ dO,
    const bf16_t* __restrict__ sst, const bf16_t* __restrict__ vnew,
    TI* __restrict__ dq, bf16_t* __restrict__ dkp, float* __restrict__ dgcp, int T, int H, int N, int V, float scale)
{
    constexpr int L = LP;
    extern __shared__ __align__(32) float sm[];
    float* DAT = sm;
    bf16_t *DB = reinterpret_cast<bf16_t*>(sm + TILEP), *SB = DB + TILEB, *VB = SB + TILEB;
    bf16_t* X = DB;                                                                   // dopo il ciclo: attn, q, k
    float *gc = reinterpret_cast<float*>(VB + TILEB), *dgc = gc + FZ_C;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    const FragPos<64> fp;
    if (t < FZ_C) { gc[t] = gcs[G.blk() * FZ_C + t]; dgc[t] = 0.0f; }
    float dqd[4][4] = {}, dat[4][4] = {};
    for (int c0 = 0; c0 < V; c0 += 64) {
        ldb_orig(DB, dO, V, G, c0, 64, 1.0f, V);
        ldb_ch(SB, sst, V, G, c0, 64, V);
        ldb_ch(VB, vnew, V, G, c0, 64, V);
        __syncthreads();
        mma_acc<false, true, 64, bf16_t, bf16_t>(DB, LB, SB, LB, FZ_C, dqd);          // dq_dec += dO Sstᵀ
        mma_acc<false, true, 64, bf16_t, bf16_t>(DB, LB, VB, LB, FZ_C, dat);          // dattn  += dO v_newᵀ
        __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) DAT[fp.row(e) * L + fp.col(n, e)] = dat[n][e];
    ldb_ch(X, attn, FZ_C, G, 0, FZ_C);
    __syncthreads();
    rowsum_add<FZ_C>(dgc, [&](int i, int j) { return DAT[i * L + j] * __bfloat162float(X[i * LB + j]); });
    colsum_add(dgc, [&](int i, int j) { return -DAT[i * L + j] * __bfloat162float(X[i * LB + j]); });
    __syncthreads();
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int i = idx / FZ_C, j = idx % FZ_C, p = i * L + j;
        DAT[p] = i >= j ? DAT[p] * __expf(gc[i] - gc[j]) : 0.0f;                    // d(q kᵀ)
    }
    ldb_orig(X, q, FZ_C, G, 0, FZ_C, scale);
    __syncthreads();
    {
        float pr[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) pr[e >> 1] += dqd[n][e] * __bfloat162float(X[fp.row(e) * LB + fp.col(n, e)]);
        frag_row_add(dgc, fp.row(0), pr[0] * __expf(gc[fp.row(0)]));
        frag_row_add(dgc, fp.row(2), pr[1] * __expf(gc[fp.row(2)]));
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) dqd[n][e] *= __expf(gc[fp.row(e)]);
    }
    {
        float kr[4][4] = {};
        mma_acc<true, false, 64, float, bf16_t>(DAT, L, X, LB, FZ_C, kr);            // dk = d(qkᵀ)ᵀ q
        st_frag_ch(dkp, FZ_C, kr, G, 0);
    }
    __syncthreads();
    ldb_orig(X, k, FZ_C, G, 0, FZ_C);
    __syncthreads();
    mma_acc<false, false, 64, float, bf16_t>(DAT, L, X, LB, FZ_C, dqd);              // dq = dq_dec e^γ + d(qkᵀ) k
    st_frag_orig(dq, FZ_C, dqd, G, 0, scale);
    __syncthreads();
    if (t < FZ_C) dgcp[G.blk() * FZ_C + t] = dgc[t];
}

// ── backward bf16 fuso ────────────────────────────────────────────────────────────────────────
// B1 fuso = out_bwd_a2 + out_bwd_b3: dO, attn e q_dec si leggono una volta sola.
//   ciclo su V:  dvext = attnᵀ dO,  dSst = q_decᵀ dO  (scritti a ogni passata)
//                dq_dec += dO Sstᵀ, dattn += dO v_newᵀ (nei registri)
//   poi come out_bwd_b3; dattn in fp32 va nello spazio di Sst e v_new, che dopo il ciclo non servono più.
template <class TI>
__global__ void __launch_bounds__(FZ_NT) out_bwd_ab(const TI* __restrict__ q, const TI* __restrict__ k,
    const float* __restrict__ gcs, const bf16_t* __restrict__ attn, const TI* __restrict__ dO,
    const bf16_t* __restrict__ sst, const bf16_t* __restrict__ vnew,
    bf16_t* __restrict__ dvext, bf16_t* __restrict__ dsst,
    TI* __restrict__ dq, bf16_t* __restrict__ dkp, float* __restrict__ dgcp, int T, int H, int N, int V, float scale)
{
    constexpr int L = LP;
    extern __shared__ __align__(32) float sm[];
    bf16_t *AB = reinterpret_cast<bf16_t*>(sm), *QB = AB + TILEB, *DB = QB + TILEB, *SB = DB + TILEB, *VB = SB + TILEB;
    float* DAT = reinterpret_cast<float*>(SB);                                        // 64×68 float ≤ 2 tile bf16
    float *gc = reinterpret_cast<float*>(VB + TILEB), *dgc = gc + FZ_C;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    const FragPos<64> fp;
    if (t < FZ_C) { gc[t] = gcs[G.blk() * FZ_C + t]; dgc[t] = 0.0f; }
    __syncthreads();
    ldb_ch(AB, attn, FZ_C, G, 0, FZ_C);
    for (int idx = t; idx < TILE; idx += FZ_NT) {                                     // q_dec = q e^γ
        const int i = idx / FZ_C, j = idx % FZ_C;
        QB[i * LB + j] = __float2bfloat16(G.valid(i) ? ldv(q[G.row(i) * FZ_C + j]) * scale * __expf(gc[i]) : 0.0f);
    }
    float dqd[4][4] = {}, dat[4][4] = {};
    for (int c0 = 0; c0 < V; c0 += 64) {
        ldb_orig(DB, dO, V, G, c0, 64, 1.0f, V);
        ldb_ch(SB, sst, V, G, c0, 64, V);
        ldb_ch(VB, vnew, V, G, c0, 64, V);
        __syncthreads();
        {
            float r[4][4] = {};
            mma_acc<true, false, 64, bf16_t, bf16_t>(AB, LB, DB, LB, FZ_C, r);        // dvext = attnᵀ dO
            st_frag_ch(dvext, V, r, G, c0, 1.0f, V);
            zero_frag(r);
            mma_acc<true, false, 64, bf16_t, bf16_t>(QB, LB, DB, LB, FZ_C, r);        // dSst = q_decᵀ dO
            st_frag_ch(dsst, V, r, G, c0, 1.0f, V);
        }
        mma_acc<false, true, 64, bf16_t, bf16_t>(DB, LB, SB, LB, FZ_C, dqd);          // dq_dec += dO Sstᵀ
        mma_acc<false, true, 64, bf16_t, bf16_t>(DB, LB, VB, LB, FZ_C, dat);          // dattn  += dO v_newᵀ
        __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) DAT[fp.row(e) * L + fp.col(n, e)] = dat[n][e];
    __syncthreads();
    rowsum_add<FZ_C>(dgc, [&](int i, int j) { return DAT[i * L + j] * __bfloat162float(AB[i * LB + j]); });
    colsum_add(dgc, [&](int i, int j) { return -DAT[i * L + j] * __bfloat162float(AB[i * LB + j]); });
    __syncthreads();
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int i = idx / FZ_C, j = idx % FZ_C, p = i * L + j;
        DAT[p] = i >= j ? DAT[p] * __expf(gc[i] - gc[j]) : 0.0f;                    // d(q kᵀ)
    }
    ldb_orig(DB, q, FZ_C, G, 0, FZ_C, scale);
    __syncthreads();
    {
        float pr[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) pr[e >> 1] += dqd[n][e] * __bfloat162float(DB[fp.row(e) * LB + fp.col(n, e)]);
        frag_row_add(dgc, fp.row(0), pr[0] * __expf(gc[fp.row(0)]));
        frag_row_add(dgc, fp.row(2), pr[1] * __expf(gc[fp.row(2)]));
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) dqd[n][e] *= __expf(gc[fp.row(e)]);
    }
    {
        float kr[4][4] = {};
        mma_acc<true, false, 64, float, bf16_t>(DAT, L, DB, LB, FZ_C, kr);           // dk = d(qkᵀ)ᵀ q
        st_frag_ch(dkp, FZ_C, kr, G, 0);
    }
    __syncthreads();
    ldb_orig(DB, k, FZ_C, G, 0, FZ_C);
    __syncthreads();
    mma_acc<false, false, 64, float, bf16_t>(DAT, L, DB, LB, FZ_C, dqd);             // dq = dq_dec e^γ + d(qkᵀ) k
    st_frag_orig(dq, FZ_C, dqd, G, 0, scale);
    __syncthreads();
    if (t < FZ_C) dgcp[G.blk() * FZ_C + t] = dgc[t];
}

// B2 fuso = prep_bwd_a2 + prep_bwd_v2 + prep_bwd_b2. Dipendono solo dal proprio blocco di token, quindi
// dw, dkd, dT, dlast e dβ_v non passano più dalla memoria globale.
//   fase 1, ciclo su V a passi di 32 (6 tile bf16):  dw = −dvt Sstᵀ, dkd = v_new dSnextᵀ, dlast = Σ dSnext⊙Sst,
//            dT = (dvt vᵀ) diag(β), dv = β Tᵀ dvt, dβ += Σ (Tᵀ dvt)⊙v
//   fase 2, come prep_bwd_b2 (due tile fp32 sullo stesso spazio della fase 1; dkd in un tile bf16 a parte)
constexpr int LB32 = 40;                         // tile bf16 larghi 32: righe da 80 byte, niente conflitti di banco
static_assert((TILEB + 5 * FZ_C * LB32) * 2 <= 2 * TILEB * 2 + TILEP * 4, "prep_bwd3: la fase 1 non deve toccare dkd");
template <class TI>
__global__ void __launch_bounds__(FZ_NT) prep_bwd3(const TI* __restrict__ k, const TI* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ gcs, const bf16_t* __restrict__ Tin,
    const bf16_t* __restrict__ dvt, const bf16_t* __restrict__ sst, const bf16_t* __restrict__ vnew,
    const bf16_t* __restrict__ dsnext, const bf16_t* __restrict__ dkp, const float* __restrict__ dgcp,
    TI* __restrict__ dv, TI* __restrict__ dk, float* __restrict__ dbeta, float* __restrict__ dg, int T, int H, int N, int V)
{
    constexpr int L = LP, W = 32, TW = FZ_C * LB32;
    extern __shared__ __align__(32) float sm[];
    // fase 1 (ciclo su V): T e 5 tile larghi 32, tutti bf16 — byte [0, 34816)
    bf16_t *TB = reinterpret_cast<bf16_t*>(sm), *DVT = TB + TILEB, *SS = DVT + TW, *VN = SS + TW, *DS = VN + TW,
           *VV = DS + TW;
    // fase 2: S1 bf16 (operandi: kβe, T, βk), S2 fp32 (dw, dT, dA, Q), k in bf16 — stesso spazio della fase 1
    bf16_t* S1 = reinterpret_cast<bf16_t*>(sm);
    float* S2 = sm + TILEB / 2;
    bf16_t* KB = reinterpret_cast<bf16_t*>(S2 + TILEP);
    bf16_t* KDB = KB + TILEB;                                                         // dkd, dalla fine della fase 1
    float *gc = reinterpret_cast<float*>(KDB + TILEB), *bt = gc + FZ_C, *dgc = bt + FZ_C, *db = dgc + FZ_C,
          *red = db + FZ_C;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    const size_t bk = G.blk();
    const FragPos<64> fp;
    const FragPos<W> fy;
    auto kb = [&](int i, int j) { return __bfloat162float(KB[i * LB + j]); };
    if (t < FZ_C) {
        gc[t] = gcs[bk * FZ_C + t];
        bt[t] = G.valid(t) ? beta[G.row(t)] : 0.0f;
        dgc[t] = dgcp[bk * FZ_C + t];
        db[t] = 0.0f;
    }
    ldb_ch(TB, Tin, FZ_C, G, 0, FZ_C);
    float dt[4][4] = {}, dkd[4][4] = {}, dl = 0.0f;
    {
        float dwr[4][4] = {};
        for (int c0 = 0; c0 < V; c0 += W) {
            ldb_ch(DVT, dvt, V, G, c0, W, 1 << 30, LB32);
            ldb_ch(SS, sst, V, G, c0, W, 1 << 30, LB32);
            ldb_ch(VN, vnew, V, G, c0, W, 1 << 30, LB32);
            ldb_ch(DS, dsnext, V, G, c0, W, 1 << 30, LB32);
            ldb_orig(VV, v, V, G, c0, W, 1.0f, 1 << 30, LB32);
            __syncthreads();
            for (int idx = t; idx < FZ_C * W; idx += FZ_NT) {
                const int p = (idx / W) * LB32 + idx % W;
                dl += __bfloat162float(DS[p]) * __bfloat162float(SS[p]);
            }
            mma_acc<false, true, 64, bf16_t, bf16_t>(DVT, LB32, SS, LB32, W, dwr);    // dvt Sstᵀ
            mma_acc<false, true, 64, bf16_t, bf16_t>(VN, LB32, DS, LB32, W, dkd);     // dkd += v_new dSnextᵀ
            mma_acc<false, true, 64, bf16_t, bf16_t>(DVT, LB32, VV, LB32, W, dt);     // dvt vᵀ
            float y[W / 16][4] = {};
            mma_acc<true, false, W, bf16_t, bf16_t>(TB, LB, DVT, LB32, FZ_C, y);      // Y = Tᵀ dvt
            float pr[2] = {0.0f, 0.0f};
#pragma unroll
            for (int n = 0; n < W / 16; n++)
#pragma unroll
                for (int e = 0; e < 4; e += 2) {
                    const int r = fy.row(e), c = fy.col(n, e);
                    const __nv_bfloat162 vv = *reinterpret_cast<const __nv_bfloat162*>(VV + r * LB32 + c);
                    pr[e >> 1] += y[n][e] * __low2float(vv) + y[n][e + 1] * __high2float(vv);
                    if (G.valid(r)) st2(dv + G.row(r) * V + c0 + c, bt[r] * y[n][e], bt[r] * y[n][e + 1]);   // dv = β Tᵀ dvt
                }
            frag_row_add(db, fy.row(0), pr[0]);
            frag_row_add(db, fy.row(2), pr[1]);
            __syncthreads();
        }
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int r = fp.row(e), c = fp.col(n, e);
                S2[r * L + c] = -dwr[n][e];                                          // S2 = dw
                KDB[r * LB + c] = __float2bfloat16(dkd[n][e]);
                dt[n][e] *= bt[c];                                                   // dT = (dvt vᵀ) diag(β)
            }
    }
    ldb_orig(KB, k, FZ_C, G, 0, FZ_C);                                               // k, una volta sola
    const float dlv = block_sum(dl, red);                                             // contiene __syncthreads
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int i = idx / FZ_C, j = idx % FZ_C;
        S1[i * LB + j] = __float2bfloat16(kb(i, j) * bt[i] * __expf(gc[i]));          // kβe
    }
    __syncthreads();
    mma_acc<false, true, 64, float, bf16_t>(S2, L, S1, LB, FZ_C, dt);                 // dT += dw kβeᵀ
    __syncthreads();
    ldb_ch(S1, Tin, FZ_C, G, 0, FZ_C);                                                // T
    __syncthreads();
    float dkr[4][4] = {};
    mma_acc<true, false, 64, bf16_t, float>(S1, LB, S2, L, FZ_C, dkr);                // d(kβe) = Tᵀ dw
    __syncthreads();
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) S2[fp.row(e) * L + fp.col(n, e)] = dt[n][e];     // S2 = dT
    {
        float pb[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int r = fp.row(e);
                pb[e >> 1] += dkr[n][e] * kb(r, fp.col(n, e)) * __expf(gc[r]);
            }
        frag_row_add(db, fp.row(0), pb[0]);
        frag_row_add(db, fp.row(2), pb[1]);
        frag_row_add(dgc, fp.row(0), pb[0] * bt[fp.row(0)]);
        frag_row_add(dgc, fp.row(2), pb[1] * bt[fp.row(2)]);
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) { const int r = fp.row(e); dkr[n][e] *= bt[r] * __expf(gc[r]); }
    }
    __syncthreads();
    mm<2, true, false, 64, bf16_t, float>(S1, LB, S2, L, S2, L, FZ_C, false);       // Tᵀ dT
    mm<2, false, true, 64, float, bf16_t>(S2, L, S1, LB, S2, L, FZ_C, false);       // dA = Tᵀ dT Tᵀ
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int i = idx / FZ_C, j = idx % FZ_C, p = i * L + j;
        S2[p] = i > j ? S2[p] * __expf(gc[i] - gc[j]) : 0.0f;                         // Q
        S1[i * LB + j] = __float2bfloat16(kb(i, j) * bt[i]);                          // βk
    }
    __syncthreads();
    float rr[4][4] = {};
    mma_acc<true, false, 64, float, bf16_t>(S2, L, S1, LB, FZ_C, rr);                // R2 = Qᵀ (βk)
    {
        float pr[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                pr[e >> 1] += kb(fp.row(e), fp.col(n, e)) * rr[n][e];
                dkr[n][e] -= rr[n][e];
            }
        frag_row_add(dgc, fp.row(0), pr[0]);
        frag_row_add(dgc, fp.row(2), pr[1]);
    }
    zero_frag(rr);
    mma_acc<false, false, 64, float, bf16_t>(S2, L, KB, LB, FZ_C, rr);               // R1 = Q k
    const float gl = gc[FZ_C - 1];
    const bf16_t* dkpb = dkp + bk * TILE;
    float part = 0.0f;
    {
        float p1[2] = {0.0f, 0.0f}, p2[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 4; e += 2) {                                          // (e, e+1): colonne vicine
                const int r = fp.row(e), c = fp.col(n, e);
                const float ee = __expf(gl - gc[r]);
                const __nv_bfloat162 kk = *reinterpret_cast<const __nv_bfloat162*>(KB + r * LB + c);
                const __nv_bfloat162 kd2 = *reinterpret_cast<const __nv_bfloat162*>(KDB + r * LB + c);
                const __nv_bfloat162 kp2 = *reinterpret_cast<const __nv_bfloat162*>(dkpb + r * FZ_C + c);
                const float kv[2] = {__low2float(kk), __high2float(kk)};
                const float kdv[2] = {__low2float(kd2), __high2float(kd2)};
                const float kpv[2] = {__low2float(kp2), __high2float(kp2)};
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    p1[e >> 1] += kv[h] * rr[n][e + h];                               // Σ k·R1
                    dkr[n][e + h] -= bt[r] * rr[n][e + h];
                    p2[e >> 1] += kdv[h] * kv[h] * ee;                                // kd = k e^(γ_last − γ)
                    dkr[n][e + h] += kdv[h] * ee + kpv[h];
                }
            }
        part = p2[0] + p2[1];
        frag_row_add(db, fp.row(0), -p1[0]);
        frag_row_add(db, fp.row(2), -p1[1]);
        frag_row_add(dgc, fp.row(0), -bt[fp.row(0)] * p1[0] - p2[0]);
        frag_row_add(dgc, fp.row(2), -bt[fp.row(2)] * p1[1] - p2[1]);
    }
    const float dgl = block_sum(part, red) + dlv * __expf(gl);
    __syncthreads();
    if (t == 0) {
        dgc[FZ_C - 1] += dgl;
        for (int c = FZ_C - 2; c >= 0; c--) dgc[c] += dgc[c + 1];                    // cumsum al contrario
    }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
        for (int e = 0; e < 4; e += 2) {
            const int r = fp.row(e);
            if (G.valid(r)) st2(dk + G.row(r) * FZ_C + fp.col(n, e), dkr[n][e], dkr[n][e + 1]);
        }
    if (t < FZ_C && G.valid(t)) { dbeta[G.row(t)] = db[t]; dg[G.row(t)] = dgc[t]; }
}

// ── passaggio di stato sui tensor core (intermedi bf16, K = 64) ────────────────────────────────
// Stesse formule di statepass_kernel (flashgdn_chunk.cuh), ma le due moltiplicazioni per blocco di token sono mm bf16:
//   forward:  X = u − w·S            S = last·S + kdᵀ·X
//   backward: X = dv_est + kd·dS     dS = last·dS + dSst − wᵀ·X
// S resta in float32 in memoria condivisa (diventa bf16 solo come operando, come in fla). 256 thread, 16 colonne.
constexpr int SP_CB = 16, SP_LA = 72, SP_LS = 20;
template <bool BWD>
__global__ void __launch_bounds__(FZ_NT) statepass_tc(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ Bm, const float* __restrict__ last,
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ E, const float* __restrict__ init,
    __nv_bfloat16* __restrict__ Y, __nv_bfloat16* __restrict__ SS, float* __restrict__ fin, int N, int V,
    const int* __restrict__ sid)
{
    // sid: sequenze impacchettate, come in statepass_kernel (flashgdn_chunk.cuh)
    using bf = __nv_bfloat16;
    const size_t BHn = gridDim.y;
    const int bh = blockIdx.y, j0 = blockIdx.x * SP_CB, t = threadIdx.x;
    __shared__ __align__(16) bf As[FZ_C * SP_LA];
    __shared__ __align__(16) bf Bs[FZ_C * SP_LA];
    __shared__ __align__(16) float Ss[FZ_C * SP_LS];
    __shared__ __align__(16) float Xs[FZ_C * SP_LS];

    auto load_mat = [&](bf* dst, const bf* src) {                    // 64 righe × 8 pezzi da 16 byte, asincrono
        for (int q = t; q < FZ_C * 8; q += FZ_NT) {
            const int r = q >> 3, c = (q & 7) * 8;
            flashgdn_cp16(dst + r * SP_LA + c, src + r * FZ_C + c);
        }
        flashgdn_cp_commit();
    };
    auto load_x = [&](int n, float* xr) {                            // 64×16 valori, 4 per thread
        const size_t blk = (size_t)bh * N + n;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int idx = t + FZ_NT * q, r = idx / SP_CB, c2 = j0 + idx % SP_CB;
            xr[q] = c2 < V ? __bfloat162float(X[(blk * FZ_C + r) * V + c2]) : 0.0f;
        }
    };
    auto put_x = [&](const float* xr) {
#pragma unroll
        for (int q = 0; q < 4; q++) { const int idx = t + FZ_NT * q; Xs[(idx / SP_CB) * SP_LS + idx % SP_CB] = xr[q]; }
    };

    for (int idx = t; idx < FZ_C * SP_CB; idx += FZ_NT) {
        const int r = idx / SP_CB, c2 = j0 + idx % SP_CB;
        const size_t s0i = sid != nullptr ? sid[BWD ? N - 1 : 0] : 0;
        Ss[r * SP_LS + idx % SP_CB] = (init != nullptr && c2 < V) ? init[((s0i * BHn + bh) * FZ_C + r) * V + c2] : 0.0f;
    }
    float xr[4];
    {
        const int n0 = BWD ? N - 1 : 0;
        load_mat(As, A + (size_t)(bh * N + n0) * TILE);
        load_x(n0, xr);
        put_x(xr);
    }
    for (int step = 0; step < N; step++) {
        const int n = BWD ? N - 1 - step : step;
        const size_t blk = (size_t)bh * N + n;
        flashgdn_cp_wait();
        __syncthreads();                                              // As, Xs, Ss pronti
        if (sid != nullptr && step > 0) {                             // cambio di sequenza
            const int sp = sid[BWD ? n + 1 : n - 1], sc = sid[n];
            if (sp != sc) {
                for (int idx = t; idx < FZ_C * SP_CB; idx += FZ_NT) {
                    const int r = idx / SP_CB, c = idx % SP_CB, c2 = j0 + c;
                    if (c2 < V) {
                        if (fin != nullptr) fin[(((size_t)sp * BHn + bh) * FZ_C + r) * V + c2] = Ss[r * SP_LS + c];
                        Ss[r * SP_LS + c] = init != nullptr ? init[(((size_t)sc * BHn + bh) * FZ_C + r) * V + c2] : 0.0f;
                    }
                }
                __syncthreads();
            }
        }
        load_mat(Bs, Bm + blk * TILE);                                // arriva durante la fase 1
        for (int idx = t; idx < FZ_C * SP_CB; idx += FZ_NT) {
            const int r = idx / SP_CB, c2 = j0 + idx % SP_CB;
            if (c2 < V) SS[(blk * FZ_C + r) * V + c2] = __float2bfloat16(Ss[r * SP_LS + idx % SP_CB]);
        }
        // fase 1: X ∓= A·S   (A = w nel forward, kd nel backward)
        mm<2, false, false, 16, bf, float>(As, SP_LA, Ss, SP_LS, Xs, SP_LS, FZ_C, true, BWD ? 1.0f : -1.0f);
        flashgdn_cp_wait();
        __syncthreads();                                              // Bs arrivato, As libero
        const bool more = step + 1 < N;
        if (more) {
            const int nn = BWD ? n - 1 : n + 1;
            load_mat(As, A + (size_t)(bh * N + nn) * TILE);
            load_x(nn, xr);
        }
        const float lst = last[blk];
        for (int idx = t; idx < FZ_C * SP_CB; idx += FZ_NT) {
            const int r = idx / SP_CB, c = idx % SP_CB, c2 = j0 + c;
            if (c2 < V) Y[(blk * FZ_C + r) * V + c2] = __float2bfloat16(Xs[r * SP_LS + c]);
            float sv = lst * Ss[r * SP_LS + c];
            if (BWD && E != nullptr && c2 < V) sv += __bfloat162float(E[(blk * FZ_C + r) * V + c2]);
            Ss[r * SP_LS + c] = sv;
        }
        __syncthreads();
        // fase 2: S ±= Bᵀ·X   (B = kd nel forward, w nel backward)
        mm<2, true, false, 16, bf, float>(Bs, SP_LA, Xs, SP_LS, Ss, SP_LS, FZ_C, true, BWD ? -1.0f : 1.0f);
        if (more) put_x(xr);
    }
    __syncthreads();
    if (fin != nullptr) {
        for (int idx = t; idx < FZ_C * SP_CB; idx += FZ_NT) {
            const int r = idx / SP_CB, c2 = j0 + idx % SP_CB;
            const size_t sl = sid != nullptr ? sid[BWD ? 0 : N - 1] : 0;
            if (c2 < V) fin[((sl * BHn + bh) * FZ_C + r) * V + c2] = Ss[r * SP_LS + idx % SP_CB];
        }
    }
}

inline void statepass_tc_fwd_launch(const __nv_bfloat16* u, const __nv_bfloat16* w, const __nv_bfloat16* kd,
                                    const float* last, const float* s0, __nv_bfloat16* vnew, __nv_bfloat16* sst,
                                    float* s_fin, int BH, int N, int V, cudaStream_t st, const int* sid = nullptr) {
    const dim3 grid((V + SP_CB - 1) / SP_CB, BH);
    statepass_tc<false><<<grid, FZ_NT, 0, st>>>(w, kd, last, u, nullptr, s0, vnew, sst, s_fin, N, V, sid);
}
inline void statepass_tc_bwd_launch(const __nv_bfloat16* w, const __nv_bfloat16* kd, const float* last,
                                    const __nv_bfloat16* dvext, const __nv_bfloat16* dsst, const float* ds_fin,
                                    __nv_bfloat16* dvt, __nv_bfloat16* dsnext, float* ds0, int BH, int N, int V,
                                    cudaStream_t st, const int* sid = nullptr) {
    const dim3 grid((V + SP_CB - 1) / SP_CB, BH);
    statepass_tc<true><<<grid, FZ_NT, 0, st>>>(kd, w, last, dvext, dsst, ds_fin, dvt, dsnext, ds0, N, V, sid);
}

// memoria condivisa (byte) di ogni kernel
constexpr int SM_F1 = (2 * TILEP + FZ_C * L32 + 256 + 2 * FZ_C) * 4;      // 45.6 KB
constexpr int SM_F2 = (2 * TILEP + 2 * FZ_C * L16 + FZ_C) * 4;            // 45.3 KB
constexpr int SM_B1A = (2 * TILEP + 2 * FZ_C * L16 + FZ_C) * 4;           // 45.3 KB
constexpr int SM_B1B = (3 * TILE + 2 * FZ_C) * 4;                         // 49.7 KB
constexpr int SM_B2A = (2 * TILEP + 2 * FZ_C * L16 + 8) * 4;              // 45.1 KB
constexpr int SM_B2V = (2 * TILE + 3 * FZ_C * L16 + 2 * FZ_C) * 4;        // 48.6 KB
constexpr int SM_B2B = (3 * TILE + 4 * FZ_C) * 4;                         // 49.2 KB
constexpr int SM_B1B2 = (2 * TILEP + 2 * FZ_C) * 4;                       // 35.3 KB (bf16, accumulatori nei registri)
constexpr int SM_F1b = TILEP * 4 + 3 * TILEB * 2 + (256 + 2 * FZ_C) * 4;   // 45.5 KB  (modalità bf16)
constexpr int SM_F2b = 4 * TILEB * 2 + FZ_C * 4;                          // 36.3 KB
constexpr int SM_B1Ab = 3 * TILEB * 2 + FZ_C * 4;                         // 27.3 KB
constexpr int SM_B2Ab = 4 * TILEB * 2 + 8 * 4;                            // 36.0 KB
constexpr int SM_B1Bb = TILEP * 4 + 3 * TILEB * 2 + 2 * FZ_C * 4;         // 44.5 KB
constexpr int SM_B2B2 = (2 * TILEP + 4 * FZ_C + 8) * 4;                   // 35.9 KB
constexpr int SM_B1ABb = 5 * TILEB * 2 + 2 * FZ_C * 4;                     // 45.5 KB (B1 fuso)
constexpr int SM_B2ALL = 3 * TILEB * 2 + TILEP * 4 + (4 * FZ_C + 8) * 4;   // 45.0 KB (B2 fuso)
constexpr int SM_B2V2 = (TILEP + 2 * FZ_C * L16 + 2 * FZ_C) * 4;          // 28.2 KB
static_assert(3 * FZ_C * L16 <= TILE, "i 3 tile stretti di out_bwd_b devono stare in X");

template <class K>
inline void set_smem(K kern, int bytes) {
    if (bytes > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}
}  // namespace flashgdn_fz

inline bool fused_ok(int K, int V) { return K == 64 && V % 32 == 0; }

// lancio di un kernel con la sua memoria condivisa dinamica
template <class Kern, class... Args>
inline void fz_go(Kern kern, int smem, dim3 grid, cudaStream_t st, Args... args) {
    flashgdn_fz::set_smem(kern, smem);
    kern<<<grid, FZ_NT, smem, st>>>(args...);
}
