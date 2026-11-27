// gdnc_fused.cuh — forma a blocchi con le parti PARALLELE fuse in kernel nostri (niente tensori intermedi
// grandi, niente trasposizioni/pad in PyTorch). Un blocco CUDA per (blocco di 64 token, batch·testa).
//
// Notazione per un blocco di C = 64 token (q già moltiplicato per scale):
//   γ = cumsum(g)   L_ij = e^(γi−γj)   G = k kᵀ
//   A_ij = −β_i G_ij L_ij (i > j)      T = (I − A)⁻¹
//   u = T diag(β) v     w = T diag(β e^γ) k     kd = k e^(γ_last − γ)    last = e^γ_last
//   attn_ij = (q kᵀ)_ij L_ij (i ≥ j)    q_dec = q e^γ     o = q_dec·Sst + attn·v_new
//
// FORWARD:  F1 prep_fwd → statepass (gdnc_chunk.cuh) → F2 out_fwd
// BACKWARD: B1a out_bwd_a, B1b out_bwd_b → statepass bwd → B2a1 prep_bwd_a, B2a2 prep_bwd_v → B2b prep_bwd_b
// Le formule sono verificate in doppia precisione contro l'autograd (errore 1e-15).
//
// Moltiplicazioni tra matrici: in memoria condivisa, con i tensor core in TF32 (TC = true, come fla)
// oppure in fp32 normale (TC = false, per controllare la correttezza).
// Requisiti: K = 64, V multiplo di 32.
#pragma once
#include <cuda_runtime.h>
#include <mma.h>
#include <type_traits>

#define FZ_C 64
#define FZ_NT 256

namespace gdnc_fz {
using namespace nvcuda;

// D[64][NC] (= oppure +=) opA[64][Kd] · opB[Kd][NC]
// opA(i,k) = TA ? A[k*lda+i] : A[i*lda+k]      opB(k,j) = TB ? B[j*ldb+k] : B[k*ldb+j]
// D può coincidere con A o B (si scrive solo dopo che tutti hanno letto), ma NON con acc = true.
// Contiene le __syncthreads necessarie prima della scrittura e dopo.
template <bool TC, bool TA, bool TB, int NC>
__device__ __forceinline__ void mm(const float* A, int lda, const float* B, int ldb, float* D, int ldd, int Kd, bool acc) {
    const int t = threadIdx.x;
    if constexpr (TC) {
        constexpr int TJ = NC / 16, NTILE = 4 * TJ, MT = (NTILE + 7) / 8;
        const int warp = t / 32;
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> cf[MT];
#pragma unroll
        for (int r = 0; r < MT; r++) {
            const int id = warp + 8 * r;
            if (id < NTILE) {
                const int ti = id / TJ, tj = id % TJ;
                if (acc) wmma::load_matrix_sync(cf[r], D + ti * 16 * ldd + tj * 16, ldd, wmma::mem_row_major);
                else wmma::fill_fragment(cf[r], 0.0f);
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
                wmma::store_matrix_sync(D + ti * 16 * ldd + tj * 16, cf[r], ldd, wmma::mem_row_major);
            }
        }
        __syncthreads();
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
                    d = acc ? d + a4[r][c] : a4[r][c];
                }
        }
        __syncthreads();
    }
}

// out[i] += Σ_{j<W} f(i, j)   (i < 64; 4 thread per riga; f deve valere 0 dove non serve)
template <int W, class F>
__device__ __forceinline__ void rowsum_add(float* out, F f) {
    const int i = threadIdx.x >> 2, s = threadIdx.x & 3;
    float a = 0.0f;
    for (int j = s; j < W; j += 4) a += f(i, j);
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    if (s == 0) out[i] += a;
}
// out[j] += Σ_{i<64} f(i, j)   (j < 64) — stesso thread per lo stesso indice di rowsum_add: niente gare
template <class F>
__device__ __forceinline__ void colsum_add(float* out, F f) {
    const int j = threadIdx.x >> 2, s = threadIdx.x & 3;
    float a = 0.0f;
    for (int i = s; i < FZ_C; i += 4) a += f(i, j);
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    if (s == 0) out[j] += a;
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

// dst[c][j] = src_orig[riga c][col0 + j] · mul   (0 oltre T)
__device__ __forceinline__ void ld_orig(float* dst, int ldd, const float* src, int D, const Geo& g, int col0, int ncols,
                                        float mul = 1.0f) {
    for (int idx = threadIdx.x; idx < FZ_C * ncols; idx += FZ_NT) {
        const int c = idx / ncols, j = idx % ncols;
        dst[c * ldd + j] = g.valid(c) ? src[g.row(c) * D + col0 + j] * mul : 0.0f;
    }
}
__device__ __forceinline__ void st_orig(float* dst, int D, const float* src, int lds, const Geo& g, int col0, int ncols,
                                        float mul = 1.0f) {
    for (int idx = threadIdx.x; idx < FZ_C * ncols; idx += FZ_NT) {
        const int c = idx / ncols, j = idx % ncols;
        if (g.valid(c)) dst[g.row(c) * D + col0 + j] = src[c * lds + j] * mul;
    }
}
// tensori "a blocchi" [BH, N, R=64, D]: base del blocco = ptr + blk·64·D
__device__ __forceinline__ void ld_ch(float* dst, int ldd, const float* src, int D, const Geo& g, int col0, int ncols) {
    const float* s = src + g.blk() * FZ_C * D;
    for (int idx = threadIdx.x; idx < FZ_C * ncols; idx += FZ_NT) {
        const int c = idx / ncols, j = idx % ncols;
        dst[c * ldd + j] = s[(size_t)c * D + col0 + j];
    }
}
__device__ __forceinline__ void st_ch(float* dst, int D, const float* src, int lds, const Geo& g, int col0, int ncols,
                                      float mul = 1.0f) {
    float* d = dst + g.blk() * FZ_C * D;
    for (int idx = threadIdx.x; idx < FZ_C * ncols; idx += FZ_NT) {
        const int c = idx / ncols, j = idx % ncols;
        d[(size_t)c * D + col0 + j] = src[c * lds + j] * mul;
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

// ── F1: prep forward ────────────────────────────────────────────────────────────────────────────
// esce: T [BH,N,64,64], γ [BH,N,64], u [BH,N,64,V], w e kd [BH,N,64,64], last [BH,N]
template <bool TC>
__global__ void __launch_bounds__(FZ_NT) prep_fwd(const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g, float* __restrict__ Tout, float* __restrict__ gcs,
    float* __restrict__ u, float* __restrict__ w, float* __restrict__ kd, float* __restrict__ last,
    int T, int H, int N, int V)
{
    extern __shared__ __align__(32) float sm[];
    float *KS = sm, *TS = sm + TILE, *XS = sm + 2 * TILE, *red = XS + FZ_C * 32, *gc = red + 256, *bt = gc + FZ_C;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    if (t < FZ_C) bt[t] = G.valid(t) ? beta[G.row(t)] : 0.0f;
    load_gamma(gc, g, G);
    ld_orig(KS, FZ_C, k, FZ_C, G, 0, FZ_C);
    __syncthreads();

    mm<TC, false, true, 64>(KS, FZ_C, KS, FZ_C, TS, FZ_C, FZ_C, false);            // G = k kᵀ
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int i = idx / FZ_C, j = idx % FZ_C;
        TS[idx] = i > j ? -bt[i] * TS[idx] * __expf(gc[i] - gc[j]) : 0.0f;          // A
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
                for (int j = 0; j < i; j++) s += TS[(16 * d + i) * FZ_C + 16 * d + j] * tc[j];
                tc[i] = s;
            }
        }
        __syncthreads();
        if (t < 64) {
#pragma unroll
            for (int i = 0; i < 16; i++) TS[(16 * d + i) * FZ_C + 16 * d + c] = tc[i];
        }
        __syncthreads();
    }
    {
        float* Mt = XS;                                      // 3 blocchi 16×16 temporanei (XS è libero)
        const int r = t / 16, cc = t % 16;
        for (int bi = 1; bi < 4; bi++) {
            for (int bj = 0; bj < bi; bj++) {
                float s = 0.0f;
                for (int kk = 16 * bj; kk < 16 * bi; kk++) s += TS[(16 * bi + r) * FZ_C + kk] * TS[kk * FZ_C + 16 * bj + cc];
                Mt[bj * 256 + r * 16 + cc] = s;
            }
            __syncthreads();
            for (int bj = 0; bj < bi; bj++) {
                float s = 0.0f;
#pragma unroll
                for (int x = 0; x < 16; x++) s += TS[(16 * bi + r) * FZ_C + 16 * bi + x] * Mt[bj * 256 + x * 16 + cc];
                TS[(16 * bi + r) * FZ_C + 16 * bj + cc] = s;
            }
            __syncthreads();
        }
    }

    st_ch(Tout, FZ_C, TS, FZ_C, G, 0, FZ_C);
    const float gl = gc[FZ_C - 1];
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int c = idx / FZ_C;
        kd[G.blk() * TILE + idx] = KS[idx] * __expf(gl - gc[c]);
    }
    if (t < FZ_C) gcs[G.blk() * FZ_C + t] = gc[t];
    if (t == 0) last[G.blk()] = __expf(gl);
    __syncthreads();

    for (int idx = t; idx < TILE; idx += FZ_NT) TS[idx] *= bt[idx % FZ_C];           // T diag(β)
    __syncthreads();
    for (int c0 = 0; c0 < V; c0 += 32) {
        ld_orig(XS, 32, v, V, G, c0, 32);
        __syncthreads();
        mm<TC, false, false, 32>(TS, FZ_C, XS, 32, XS, 32, FZ_C, false);             // u = T diag(β) v
        st_ch(u, V, XS, 32, G, c0, 32);
        __syncthreads();
    }
    for (int idx = t; idx < TILE; idx += FZ_NT) TS[idx] *= __expf(gc[idx % FZ_C]);   // T diag(β e^γ)
    __syncthreads();
    mm<TC, false, false, 64>(TS, FZ_C, KS, FZ_C, KS, FZ_C, FZ_C, false);            // w
    st_ch(w, FZ_C, KS, FZ_C, G, 0, FZ_C);
}

// ── F2: output forward ──────────────────────────────────────────────────────────────────────────
// o = q_dec·Sst + attn·v_new  (o in [B,T,H,V]); salva attn [BH,N,64,64] per il backward
template <bool TC>
__global__ void __launch_bounds__(FZ_NT) out_fwd(const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ gcs, const float* __restrict__ sst, const float* __restrict__ vnew,
    float* __restrict__ o, float* __restrict__ attn, int T, int H, int N, int V, float scale)
{
    extern __shared__ __align__(32) float sm[];
    float *QS = sm, *AT = sm + TILE, *SB = sm + 2 * TILE, *VB = SB + FZ_C * 32, *gc = VB + FZ_C * 32;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    if (t < FZ_C) gc[t] = gcs[G.blk() * FZ_C + t];
    ld_orig(QS, FZ_C, q, FZ_C, G, 0, FZ_C, scale);
    ld_orig(AT, FZ_C, k, FZ_C, G, 0, FZ_C);
    __syncthreads();
    mm<TC, false, true, 64>(QS, FZ_C, AT, FZ_C, AT, FZ_C, FZ_C, false);             // q kᵀ
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int i = idx / FZ_C, j = idx % FZ_C;
        AT[idx] = i >= j ? AT[idx] * __expf(gc[i] - gc[j]) : 0.0f;
        QS[idx] *= __expf(gc[i]);                                                    // q_dec
    }
    __syncthreads();
    st_ch(attn, FZ_C, AT, FZ_C, G, 0, FZ_C);
    for (int c0 = 0; c0 < V; c0 += 32) {
        ld_ch(SB, 32, sst, V, G, c0, 32);
        ld_ch(VB, 32, vnew, V, G, c0, 32);
        __syncthreads();
        mm<TC, false, false, 32>(QS, FZ_C, SB, 32, SB, 32, FZ_C, false);
        mm<TC, false, false, 32>(AT, FZ_C, VB, 32, SB, 32, FZ_C, true);
        st_orig(o, V, SB, 32, G, c0, 32);
        __syncthreads();
    }
}

// ── B1a: dvext = attnᵀ dO,  dSst = q_decᵀ dO ────────────────────────────────────────────────────
template <bool TC>
__global__ void __launch_bounds__(FZ_NT) out_bwd_a(const float* __restrict__ q, const float* __restrict__ gcs,
    const float* __restrict__ attn, const float* __restrict__ dO, float* __restrict__ dvext, float* __restrict__ dsst,
    int T, int H, int N, int V, float scale)
{
    extern __shared__ __align__(32) float sm[];
    float *AT = sm, *QD = sm + TILE, *DOt = sm + 2 * TILE, *OUT = DOt + FZ_C * 32, *gc = OUT + FZ_C * 32;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    if (t < FZ_C) gc[t] = gcs[G.blk() * FZ_C + t];
    __syncthreads();
    ld_ch(AT, FZ_C, attn, FZ_C, G, 0, FZ_C);
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int c = idx / FZ_C, j = idx % FZ_C;
        QD[idx] = G.valid(c) ? q[G.row(c) * FZ_C + j] * scale * __expf(gc[c]) : 0.0f;
    }
    for (int c0 = 0; c0 < V; c0 += 32) {
        ld_orig(DOt, 32, dO, V, G, c0, 32);
        __syncthreads();
        mm<TC, true, false, 32>(AT, FZ_C, DOt, 32, OUT, 32, FZ_C, false);
        st_ch(dvext, V, OUT, 32, G, c0, 32);
        __syncthreads();
        mm<TC, true, false, 32>(QD, FZ_C, DOt, 32, OUT, 32, FZ_C, false);
        st_ch(dsst, V, OUT, 32, G, c0, 32);
        __syncthreads();
    }
}

// ── B1b: dq (finale), dk e dγ dalla parte degli output ──────────────────────────────────────────
template <bool TC>
__global__ void __launch_bounds__(FZ_NT) out_bwd_b(const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ gcs, const float* __restrict__ attn, const float* __restrict__ dO,
    const float* __restrict__ sst, const float* __restrict__ vnew,
    float* __restrict__ dq, float* __restrict__ dkp, float* __restrict__ dgcp, int T, int H, int N, int V, float scale)
{
    extern __shared__ __align__(32) float sm[];
    float *DQD = sm, *DAT = sm + TILE, *X = sm + 2 * TILE, *gc = X + TILE, *dgc = gc + FZ_C;
    float *DOt = X, *St = X + FZ_C * 16, *Vt = X + FZ_C * 32;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    if (t < FZ_C) { gc[t] = gcs[G.blk() * FZ_C + t]; dgc[t] = 0.0f; }
    for (int c0 = 0; c0 < V; c0 += 16) {
        ld_orig(DOt, 16, dO, V, G, c0, 16);
        ld_ch(St, 16, sst, V, G, c0, 16);
        ld_ch(Vt, 16, vnew, V, G, c0, 16);
        __syncthreads();
        mm<TC, false, true, 64>(DOt, 16, St, 16, DQD, FZ_C, 16, c0 > 0);           // dq_dec += dO Sstᵀ
        mm<TC, false, true, 64>(DOt, 16, Vt, 16, DAT, FZ_C, 16, c0 > 0);           // dattn  += dO v_newᵀ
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
template <bool TC>
__global__ void __launch_bounds__(FZ_NT) prep_bwd_a(const float* __restrict__ dvt, const float* __restrict__ sst,
    const float* __restrict__ vnew, const float* __restrict__ dsnext,
    float* __restrict__ dw, float* __restrict__ dkd, float* __restrict__ dlast, int T, int H, int N, int V)
{
    extern __shared__ __align__(32) float sm[];
    float *DW = sm, *DKD = sm + TILE, *A1 = sm + 2 * TILE, *S1 = A1 + FZ_C * 16, *V1 = S1 + FZ_C * 16,
          *D1 = V1 + FZ_C * 16, *red = D1 + FZ_C * 16;
    const Geo G(T, H, N);
    float dl = 0.0f;
    for (int c0 = 0; c0 < V; c0 += 16) {
        ld_ch(A1, 16, dvt, V, G, c0, 16);
        ld_ch(S1, 16, sst, V, G, c0, 16);
        ld_ch(V1, 16, vnew, V, G, c0, 16);
        ld_ch(D1, 16, dsnext, V, G, c0, 16);
        __syncthreads();
        for (int idx = threadIdx.x; idx < FZ_C * 16; idx += FZ_NT) dl += D1[idx] * S1[idx];
        mm<TC, false, true, 64>(A1, 16, S1, 16, DW, FZ_C, 16, c0 > 0);
        mm<TC, false, true, 64>(V1, 16, D1, 16, DKD, FZ_C, 16, c0 > 0);
    }
    st_ch(dw, FZ_C, DW, FZ_C, G, 0, FZ_C, -1.0f);
    st_ch(dkd, FZ_C, DKD, FZ_C, G, 0, FZ_C);
    const float s = block_sum(dl, red);
    if (threadIdx.x == 0) dlast[G.blk()] = s;
}

// ── B2a2: dv (finale), dT parziale = dvt vᵀ diag(β), dβ dalla parte di u ──────────────────────────
template <bool TC>
__global__ void __launch_bounds__(FZ_NT) prep_bwd_v(const float* __restrict__ v, const float* __restrict__ beta,
    const float* __restrict__ Tin, const float* __restrict__ dvt,
    float* __restrict__ dv, float* __restrict__ dTout, float* __restrict__ dbv, int T, int H, int N, int V)
{
    extern __shared__ __align__(32) float sm[];
    float *TS = sm, *DT = sm + TILE, *A1 = sm + 2 * TILE, *V1 = A1 + FZ_C * 16, *Y = V1 + FZ_C * 16,
          *bt = Y + FZ_C * 16, *db = bt + FZ_C;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    if (t < FZ_C) { bt[t] = G.valid(t) ? beta[G.row(t)] : 0.0f; db[t] = 0.0f; }
    ld_ch(TS, FZ_C, Tin, FZ_C, G, 0, FZ_C);
    for (int c0 = 0; c0 < V; c0 += 16) {
        ld_ch(A1, 16, dvt, V, G, c0, 16);
        ld_orig(V1, 16, v, V, G, c0, 16);
        __syncthreads();
        mm<TC, false, true, 64>(A1, 16, V1, 16, DT, FZ_C, 16, c0 > 0);             // dvt vᵀ
        mm<TC, true, false, 16>(TS, FZ_C, A1, 16, Y, 16, FZ_C, false);              // Tᵀ dvt
        rowsum_add<16>(db, [&](int i, int j) { return Y[i * 16 + j] * V1[i * 16 + j]; });
        __syncthreads();
        for (int idx = t; idx < FZ_C * 16; idx += FZ_NT) Y[idx] *= bt[idx / 16];
        __syncthreads();
        st_orig(dv, V, Y, 16, G, c0, 16);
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
template <bool TC>
__global__ void __launch_bounds__(FZ_NT) prep_bwd_b(const float* __restrict__ k, const float* __restrict__ beta,
    const float* __restrict__ gcs, const float* __restrict__ Tin, const float* __restrict__ dw_in,
    const float* __restrict__ dkd, const float* __restrict__ dlast, const float* __restrict__ dT_in,
    const float* __restrict__ dkp, const float* __restrict__ dgcp, const float* __restrict__ dbv,
    float* __restrict__ dk, float* __restrict__ dbeta, float* __restrict__ dg, int T, int H, int N)
{
    extern __shared__ __align__(32) float sm[];
    float *X0 = sm, *X1 = sm + TILE, *X2 = sm + 2 * TILE;
    float *gc = sm + 3 * TILE, *bt = gc + FZ_C, *dgc = bt + FZ_C, *db = dgc + FZ_C;
    const Geo G(T, H, N);
    const int t = threadIdx.x;
    const size_t bk = G.blk();
    auto kg = [&](int i, int j) { return G.valid(i) ? k[G.row(i) * FZ_C + j] : 0.0f; };     // k da memoria globale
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
    const float* dkdb = dkd + bk * TILE;
    const float* dkpb = dkp + bk * TILE;
    rowsum_add<FZ_C>(dgc, [&](int i, int j) { return -dkdb[i * FZ_C + j] * X1[i * FZ_C + j] * __expf(gl - gc[i]); });
    float part = 0.0f;
    for (int idx = t; idx < TILE; idx += FZ_NT) {
        const int c = idx / FZ_C;
        const float e = __expf(gl - gc[c]);
        part += dkdb[idx] * X1[idx] * e;
        X0[idx] += dkdb[idx] * e + dkpb[idx];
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

// memoria condivisa (byte) di ogni kernel
constexpr int SM_F1 = (2 * TILE + FZ_C * 32 + 256 + 2 * FZ_C) * 4;
constexpr int SM_F2 = (2 * TILE + 2 * FZ_C * 32 + FZ_C) * 4;
constexpr int SM_B1A = (2 * TILE + 2 * FZ_C * 32 + FZ_C) * 4;
constexpr int SM_B1B = (3 * TILE + 2 * FZ_C) * 4;
constexpr int SM_B2A = (2 * TILE + 4 * FZ_C * 16 + 8) * 4;
constexpr int SM_B2V = (2 * TILE + 3 * FZ_C * 16 + 2 * FZ_C) * 4;
constexpr int SM_B2B = (3 * TILE + 4 * FZ_C) * 4;

template <class K>
inline void set_smem(K kern, int bytes) {
    if (bytes > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}
}  // namespace gdnc_fz

inline bool fused_ok(int K, int V) { return K == 64 && V % 32 == 0; }

#define FZ_LAUNCH(kern, smem, ...)                                                  \
    do {                                                                            \
        if (tc) { gdnc_fz::set_smem(gdnc_fz::kern<true>, smem);                     \
                  gdnc_fz::kern<true><<<grid, FZ_NT, smem, st>>>(__VA_ARGS__); }    \
        else    { gdnc_fz::set_smem(gdnc_fz::kern<false>, smem);                    \
                  gdnc_fz::kern<false><<<grid, FZ_NT, smem, st>>>(__VA_ARGS__); }   \
    } while (0)
