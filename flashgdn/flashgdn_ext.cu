// flashgdn_ext.cu — il "ponte" tra PyTorch e il kernel: riceve tensori torch, controlla forme e tipi, lancia il kernel.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include "flashgdn_kernel.cuh"
#include "flashgdn_bwd_kernel.cuh"
#include "flashgdn_chunk.cuh"         // forma a blocchi: passaggio di stato
#include "flashgdn_fused.cuh"         // forma a blocchi con le parti parallele fuse
#include "flashgdn_opt.cuh"          // kernel ottimizzati (usati quando K ≤ 128 e V ≤ 128)

#define CHECK_IN(x) TORCH_CHECK((x).is_cuda() && (x).is_contiguous() && (x).scalar_type() == torch::kFloat32, \
                                #x " deve essere un tensore CUDA float32 contiguo")

// ritorna {o, stato_finale} (stato_finale vuoto se out_state = false)
std::vector<torch::Tensor> recurrent_fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                                         torch::Tensor beta, torch::Tensor g,
                                         c10::optional<torch::Tensor> s0, double scale, bool out_state) {
    CHECK_IN(q); CHECK_IN(k); CHECK_IN(v); CHECK_IN(beta); CHECK_IN(g);
    TORCH_CHECK(q.dim() == 4 && k.sizes() == q.sizes(), "q e k devono essere [B, T, H, K]");
    const int B = q.size(0), T = q.size(1), H = q.size(2), K = q.size(3);
    TORCH_CHECK(v.dim() == 4 && v.size(0) == B && v.size(1) == T && v.size(2) == H, "v deve essere [B, T, H, V]");
    const int V = v.size(3);
    TORCH_CHECK(beta.sizes() == g.sizes() && beta.dim() == 3 && beta.size(0) == B && beta.size(1) == T && beta.size(2) == H,
                "beta e g devono essere [B, T, H]");
    TORCH_CHECK(K <= 128, "FlashGDN supporta K fino a 128");

    const float* s0p = nullptr;
    if (s0.has_value() && s0->defined()) {
        CHECK_IN(*s0);
        TORCH_CHECK(s0->dim() == 4 && s0->size(0) == B && s0->size(1) == H && s0->size(2) == K && s0->size(3) == V,
                    "lo stato iniziale deve essere [B, H, K, V]");
        s0p = s0->data_ptr<float>();
    }

    auto o = torch::empty({B, T, H, V}, v.options());
    auto s_out = out_state ? torch::empty({B, H, K, V}, v.options()) : torch::Tensor();

    float* sp = out_state ? s_out.data_ptr<float>() : nullptr;
    if (flashgdn_opt_ok(K, V))
        flashgdn_fwd_opt_launch(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), beta.data_ptr<float>(),
                            g.data_ptr<float>(), s0p, o.data_ptr<float>(), sp, nullptr,
                            B, T, H, K, V, (float)scale, at::cuda::getCurrentCUDAStream());
    else
        gdn_recurrent_launch(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
                             beta.data_ptr<float>(), g.data_ptr<float>(), s0p, o.data_ptr<float>(), sp,
                             B, T, H, K, V, (float)scale, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {o, s_out};
}

// ── training ─────────────────────────────────────────────────────────────────────────────────────
// forward che salva anche i checkpoint dello stato: ritorna {o, stato_finale, ckpt}
std::vector<torch::Tensor> recurrent_fwd_train(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                                               torch::Tensor beta, torch::Tensor g,
                                               c10::optional<torch::Tensor> s0, double scale) {
    CHECK_IN(q); CHECK_IN(k); CHECK_IN(v); CHECK_IN(beta); CHECK_IN(g);
    const int B = q.size(0), T = q.size(1), H = q.size(2), K = q.size(3), V = v.size(3);
    TORCH_CHECK(K <= 128, "FlashGDN supporta K fino a 128");
    const float* s0p = nullptr;
    if (s0.has_value() && s0->defined()) { CHECK_IN(*s0); s0p = s0->data_ptr<float>(); }
    const int nseg = (T + FGDN_CK - 1) / FGDN_CK;
    auto o = torch::empty({B, T, H, V}, v.options());
    auto s_out = torch::empty({B, H, K, V}, v.options());
    const bool opt = flashgdn_opt_ok(K, V);
    auto ckpt = opt ? torch::empty({B * H, nseg, flashgdn_slot(K, V)}, v.options())
                    : torch::empty({B * H, nseg, K, V}, v.options());
    if (opt)
        flashgdn_fwd_opt_launch(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), beta.data_ptr<float>(),
                            g.data_ptr<float>(), s0p, o.data_ptr<float>(), s_out.data_ptr<float>(), ckpt.data_ptr<float>(),
                            B, T, H, K, V, (float)scale, at::cuda::getCurrentCUDAStream());
    else
        gdn_fwd_ckpt_launch(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), beta.data_ptr<float>(),
                            g.data_ptr<float>(), s0p, o.data_ptr<float>(), s_out.data_ptr<float>(), ckpt.data_ptr<float>(),
                            B, T, H, K, V, (float)scale, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {o, s_out, ckpt};
}

// backward: ritorna {dq, dk, dv, dbeta, dg, ds0}
std::vector<torch::Tensor> recurrent_bwd(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                                         torch::Tensor beta, torch::Tensor g, torch::Tensor ckpt,
                                         torch::Tensor dO, c10::optional<torch::Tensor> ds_out, double scale) {
    CHECK_IN(q); CHECK_IN(k); CHECK_IN(v); CHECK_IN(beta); CHECK_IN(g); CHECK_IN(ckpt); CHECK_IN(dO);
    const int B = q.size(0), T = q.size(1), H = q.size(2), K = q.size(3), V = v.size(3);
    const float* dsp = nullptr;
    if (ds_out.has_value() && ds_out->defined()) { CHECK_IN(*ds_out); dsp = ds_out->data_ptr<float>(); }
    auto dq = torch::zeros_like(q), dk = torch::zeros_like(k), dv = torch::empty_like(v);
    auto dbeta = torch::zeros_like(beta), dg = torch::zeros_like(g);
    auto ds0 = torch::empty({B, H, K, V}, v.options());
    const bool opt = flashgdn_opt_ok(K, V);
    auto buf = opt ? torch::empty({B * H, FGDN_CK, flashgdn_slot(K, V)}, v.options())
                   : torch::empty({B * H, FGDN_CK, K, V}, v.options());
    if (opt)
        flashgdn_bwd_opt_launch(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), beta.data_ptr<float>(),
                            g.data_ptr<float>(), ckpt.data_ptr<float>(), dO.data_ptr<float>(), dsp,
                            dq.data_ptr<float>(), dk.data_ptr<float>(), dv.data_ptr<float>(), dbeta.data_ptr<float>(),
                            dg.data_ptr<float>(), ds0.data_ptr<float>(), buf.data_ptr<float>(),
                            B, T, H, K, V, (float)scale, at::cuda::getCurrentCUDAStream());
    else
    gdn_bwd_launch(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), beta.data_ptr<float>(),
                   g.data_ptr<float>(), ckpt.data_ptr<float>(), dO.data_ptr<float>(), dsp,
                   dq.data_ptr<float>(), dk.data_ptr<float>(), dv.data_ptr<float>(), dbeta.data_ptr<float>(),
                   dg.data_ptr<float>(), ds0.data_ptr<float>(), buf.data_ptr<float>(),
                   B, T, H, K, V, (float)scale, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dk, dv, dbeta, dg, ds0};
}

// ── forma a blocchi: passaggio di stato ─────────────────────────────────────────────────────────
// ritorna {v_new [BH,N,C,V], Sst [BH,N,K,V], S_fin [BH,K,V]}
std::vector<torch::Tensor> statepass_forward(torch::Tensor u, torch::Tensor w, torch::Tensor kd,
                                             torch::Tensor last, c10::optional<torch::Tensor> s0) {
    CHECK_IN(u); CHECK_IN(w); CHECK_IN(kd); CHECK_IN(last);
    const int BH = u.size(0), N = u.size(1), V = u.size(3), K = w.size(3);
    TORCH_CHECK(u.size(2) == FGDN_C && w.size(2) == FGDN_C, "blocchi da 64 token");
    TORCH_CHECK(statepass_ok(K, V), "forma a blocchi: K <= 64");
    const float* s0p = nullptr;
    if (s0.has_value() && s0->defined()) { CHECK_IN(*s0); s0p = s0->data_ptr<float>(); }
    auto vnew = torch::empty_like(u);
    auto sst = torch::empty({BH, N, K, V}, u.options());
    auto sfin = torch::empty({BH, K, V}, u.options());
    statepass_fwd_launch(u.data_ptr<float>(), w.data_ptr<float>(), kd.data_ptr<float>(), last.data_ptr<float>(), s0p,
                         vnew.data_ptr<float>(), sst.data_ptr<float>(), sfin.data_ptr<float>(), BH, N, K, V,
                         at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {vnew, sst, sfin};
}

// ritorna {dvt [BH,N,C,V], dSnext [BH,N,K,V], dS0 [BH,K,V]}
std::vector<torch::Tensor> statepass_backward(torch::Tensor w, torch::Tensor kd, torch::Tensor last,
                                              torch::Tensor dvext, c10::optional<torch::Tensor> dsst,
                                              c10::optional<torch::Tensor> ds_fin) {
    CHECK_IN(w); CHECK_IN(kd); CHECK_IN(last); CHECK_IN(dvext);
    const int BH = dvext.size(0), N = dvext.size(1), V = dvext.size(3), K = w.size(3);
    const float* dsstp = nullptr; const float* dsfp = nullptr;
    if (dsst.has_value() && dsst->defined()) { CHECK_IN(*dsst); dsstp = dsst->data_ptr<float>(); }
    if (ds_fin.has_value() && ds_fin->defined()) { CHECK_IN(*ds_fin); dsfp = ds_fin->data_ptr<float>(); }
    auto dvt = torch::empty_like(dvext);
    auto dsnext = torch::empty({BH, N, K, V}, dvext.options());
    auto ds0 = torch::empty({BH, K, V}, dvext.options());
    statepass_bwd_launch(w.data_ptr<float>(), kd.data_ptr<float>(), last.data_ptr<float>(), dvext.data_ptr<float>(),
                         dsstp, dsfp, dvt.data_ptr<float>(), dsnext.data_ptr<float>(), ds0.data_ptr<float>(),
                         BH, N, K, V, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dvt, dsnext, ds0};
}

// ── forma a blocchi FUSA ─────────────────────────────────────────────────────────────────────────
// q, k, v (e dO) in float32, bf16 o fp16 (tutti uguali); β e g in float32. o, dq, dk, dv nel tipo di q.
#define CHECK_TI(x) TORCH_CHECK((x).is_cuda() && (x).is_contiguous() && \
    ((x).scalar_type() == torch::kFloat32 || (x).scalar_type() == torch::kBFloat16 || (x).scalar_type() == torch::kHalf), \
    #x " deve essere un tensore CUDA contiguo float32, bf16 o fp16")

template <class F>
static void fz_dispatch(at::ScalarType t, F f) {
    if (t == torch::kBFloat16) f(__nv_bfloat16{});
    else if (t == torch::kHalf) f(__half{});
    else f(float{});
}
template <class T> static const T* CP(const torch::Tensor& x) { return reinterpret_cast<const T*>(x.data_ptr()); }
template <class T> static T* MP(torch::Tensor& x) { return reinterpret_cast<T*>(x.data_ptr()); }

// sequenze impacchettate: sid int32 [N] crescente da 0 a nseq−1, solo con B = 1
static const int* sid_check(const c10::optional<torch::Tensor>& sid, int B, int N, int64_t nseq) {
    TORCH_CHECK(nseq >= 1, "nseq >= 1");
    if (!sid.has_value() || !sid->defined()) { TORCH_CHECK(nseq == 1, "nseq > 1 richiede sid"); return nullptr; }
    TORCH_CHECK(sid->is_cuda() && sid->is_contiguous() && sid->scalar_type() == torch::kInt32 && sid->numel() == N,
                "sid: tensore CUDA int32 contiguo con un valore per blocco di token");
    TORCH_CHECK(B == 1, "sequenze impacchettate: B deve essere 1");
    return sid->data_ptr<int>();
}

template <int TC, class TI>
static void fused_fwd_impl(torch::Tensor& q, torch::Tensor& k, torch::Tensor& v, torch::Tensor& beta, torch::Tensor& g,
                           const float* s0p, torch::Tensor& Tm, torch::Tensor& gcs, torch::Tensor& u, torch::Tensor& w,
                           torch::Tensor& kd, torch::Tensor& last, torch::Tensor& attn, torch::Tensor& sst,
                           torch::Tensor& vnew, torch::Tensor& sfin, torch::Tensor& o, int T, int H, int N, int V, float scale,
                           const int* sid) {
    using TM = flashgdn_fz::TMt<TC>;
    using namespace flashgdn_fz;
    auto st = at::cuda::getCurrentCUDAStream();
    const dim3 grid(N, q.size(0) * H);
    const int BH = q.size(0) * H;
    if constexpr (TC == 2)
        fz_go(prep_fwd2<TI>, SM_F1b, grid, st, CP<TI>(k), CP<TI>(v), CP<float>(beta), CP<float>(g), MP<TM>(Tm), MP<float>(gcs),
              MP<TM>(u), MP<TM>(w), MP<TM>(kd), MP<float>(last), T, H, N, V);
    else
        fz_go(prep_fwd<TC, TI>, SM_F1, grid, st, CP<TI>(k), CP<TI>(v), CP<float>(beta), CP<float>(g), MP<TM>(Tm), MP<float>(gcs),
              MP<TM>(u), MP<TM>(w), MP<TM>(kd), MP<float>(last), T, H, N, V);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if constexpr (TC != 0)      // intermedi bf16: passaggio di stato sui tensor core
        statepass_tc_fwd_launch(CP<TM>(u), CP<TM>(w), CP<TM>(kd), CP<float>(last), s0p, MP<TM>(vnew), MP<TM>(sst),
                                MP<float>(sfin), BH, N, V, st, sid);
    else
        statepass_fwd_launch<TM>(CP<TM>(u), CP<TM>(w), CP<TM>(kd), CP<float>(last), s0p, MP<TM>(vnew), MP<TM>(sst),
                                 MP<float>(sfin), BH, N, 64, V, st, sid);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if constexpr (TC == 2)
        fz_go(out_fwd2<TI>, SM_F2b, grid, st, CP<TI>(q), CP<TI>(k), CP<float>(gcs), CP<TM>(sst), CP<TM>(vnew), MP<TI>(o),
              MP<TM>(attn), T, H, N, V, scale);
    else
        fz_go(out_fwd<TC, TI>, SM_F2, grid, st, CP<TI>(q), CP<TI>(k), CP<float>(gcs), CP<TM>(sst), CP<TM>(vnew), MP<TI>(o),
              MP<TM>(attn), T, H, N, V, scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ritorna {o, s_fin, T, γ, attn, Sst, v_new, w, kd, last}  (tutto tranne o e s_fin serve al backward)
// sid (opzionale): int32 [N], sequenza di ogni blocco di token (sequenze impacchettate, B = 1); allora s0 e s_fin
// sono [n_seq, H, 64, V]. Senza sid: [B, H, 64, V].
// mode: 0 = fp32 (intermedi float32, niente tensor core), 1 = tensor core TF32, 2 = tensor core bf16 (come fla).
// Con mode 1 e 2 gli intermedi sono bf16.
std::vector<torch::Tensor> fused_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor beta,
                                         torch::Tensor g, c10::optional<torch::Tensor> s0, double scale, int64_t mode,
                                         c10::optional<torch::Tensor> sid, int64_t nseq) {
    CHECK_TI(q); CHECK_TI(k); CHECK_TI(v); CHECK_IN(beta); CHECK_IN(g);
    TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type(), "q, k, v dello stesso tipo");
    const int B = q.size(0), T = q.size(1), H = q.size(2), K = q.size(3), V = v.size(3);
    TORCH_CHECK(fused_ok(K, V), "forma fusa: K = 64 e V multiplo di 32");
    const int N = (T + FZ_C - 1) / FZ_C, BH = B * H;
    TORCH_CHECK(mode >= 0 && mode <= 2, "mode: 0 fp32, 1 tf32, 2 bf16");
    auto of = beta.options(), om = beta.options().dtype(mode ? torch::kBFloat16 : torch::kFloat32);
    auto Tm = torch::empty({BH, N, 64, 64}, om), gcs = torch::empty({BH, N, 64}, of);
    auto u = torch::empty({BH, N, 64, V}, om), w = torch::empty({BH, N, 64, 64}, om), kd = torch::empty_like(w);
    auto last = torch::empty({BH, N}, of), attn = torch::empty({BH, N, 64, 64}, om);
    const int* sidp = sid_check(sid, B, N, nseq);
    auto sst = torch::empty({BH, N, 64, V}, om), vnew = torch::empty_like(u), sfin = torch::empty({nseq * BH, 64, V}, of);
    auto o = torch::empty({B, T, H, V}, q.options());
    const float* s0p = nullptr;
    if (s0.has_value() && s0->defined()) {
        CHECK_IN(*s0); TORCH_CHECK(s0->numel() == nseq * BH * 64 * V, "s0: [n_seq·B, H, 64, V]");
        s0p = s0->data_ptr<float>();
    }
    fz_dispatch(q.scalar_type(), [&](auto tag) {
        using TI = decltype(tag);
#define FWD_ARGS q, k, v, beta, g, s0p, Tm, gcs, u, w, kd, last, attn, sst, vnew, sfin, o, T, H, N, V, (float)scale, sidp
        if (mode == 2) fused_fwd_impl<2, TI>(FWD_ARGS);
        else if (mode == 1) fused_fwd_impl<1, TI>(FWD_ARGS);
        else fused_fwd_impl<0, TI>(FWD_ARGS);
#undef FWD_ARGS
    });
    return {o, sfin.view({nseq * B, H, 64, V}), Tm, gcs, attn, sst, vnew, w, kd, last};
}

template <int TC, class TI>
static void fused_bwd_impl(torch::Tensor& q, torch::Tensor& k, torch::Tensor& v, torch::Tensor& beta, torch::Tensor& Tm,
                           torch::Tensor& gcs, torch::Tensor& attn, torch::Tensor& sst, torch::Tensor& vnew,
                           torch::Tensor& w, torch::Tensor& kd, torch::Tensor& last, torch::Tensor& dO, const float* dsfp,
                           torch::Tensor& dvext, torch::Tensor& dsst, torch::Tensor& dq, torch::Tensor& dkp,
                           torch::Tensor& dgcp, torch::Tensor& dvt, torch::Tensor& dsnext, torch::Tensor& ds0,
                           torch::Tensor& dw, torch::Tensor& dkd, torch::Tensor& dlast, torch::Tensor& dv, torch::Tensor& dT,
                           torch::Tensor& dbv, torch::Tensor& dk, torch::Tensor& dbeta, torch::Tensor& dg,
                           int T, int H, int N, int V, float scale, const int* sid) {
    using TM = flashgdn_fz::TMt<TC>;
    using namespace flashgdn_fz;
    auto st = at::cuda::getCurrentCUDAStream();
    const int BH = q.size(0) * H;
    const dim3 grid(N, BH);
    if constexpr (TC == 2) {                       // B1 fuso: un kernel al posto di out_bwd_a2 + out_bwd_b3
        fz_go(out_bwd_ab<TI>, SM_B1ABb, grid, st, CP<TI>(q), CP<TI>(k), CP<float>(gcs), CP<TM>(attn), CP<TI>(dO),
              CP<TM>(sst), CP<TM>(vnew), MP<TM>(dvext), MP<TM>(dsst), MP<TI>(dq), MP<TM>(dkp), MP<float>(dgcp),
              T, H, N, V, scale);
    } else {
        fz_go(out_bwd_a<TC, TI>, SM_B1A, grid, st, CP<TI>(q), CP<float>(gcs), CP<TM>(attn), CP<TI>(dO), MP<TM>(dvext),
              MP<TM>(dsst), T, H, N, V, scale);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        fz_go(out_bwd_b<TC, TI>, SM_B1B, grid, st, CP<TI>(q), CP<TI>(k), CP<float>(gcs), CP<TM>(attn), CP<TI>(dO),
              CP<TM>(sst), CP<TM>(vnew), MP<TI>(dq), MP<TM>(dkp), MP<float>(dgcp), T, H, N, V, scale);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if constexpr (TC != 0)
        statepass_tc_bwd_launch(CP<TM>(w), CP<TM>(kd), CP<float>(last), CP<TM>(dvext), CP<TM>(dsst), dsfp, MP<TM>(dvt),
                                MP<TM>(dsnext), MP<float>(ds0), BH, N, V, st, sid);
    else
        statepass_bwd_launch<TM>(CP<TM>(w), CP<TM>(kd), CP<float>(last), CP<TM>(dvext), CP<TM>(dsst), dsfp, MP<TM>(dvt),
                                 MP<TM>(dsnext), MP<float>(ds0), BH, N, 64, V, st, sid);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if constexpr (TC == 2) {                       // B2 fuso: un kernel al posto dei tre prep_bwd
        fz_go(prep_bwd3<TI>, SM_B2ALL, grid, st, CP<TI>(k), CP<TI>(v), CP<float>(beta), CP<float>(gcs), CP<TM>(Tm),
              CP<TM>(dvt), CP<TM>(sst), CP<TM>(vnew), CP<TM>(dsnext), CP<TM>(dkp), CP<float>(dgcp),
              MP<TI>(dv), MP<TI>(dk), MP<float>(dbeta), MP<float>(dg), T, H, N, V);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
    if constexpr (TC == 2)
        fz_go(prep_bwd_a2, SM_B2Ab, grid, st, CP<TM>(dvt), CP<TM>(sst), CP<TM>(vnew), CP<TM>(dsnext), MP<TM>(dw),
              MP<TM>(dkd), MP<float>(dlast), T, H, N, V);
    else
        fz_go(prep_bwd_a<TC>, SM_B2A, grid, st, CP<TM>(dvt), CP<TM>(sst), CP<TM>(vnew), CP<TM>(dsnext), MP<TM>(dw),
              MP<TM>(dkd), MP<float>(dlast), T, H, N, V);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if constexpr (TC == 2)
        fz_go(prep_bwd_v2<TI>, SM_B2V2, grid, st, CP<TI>(v), CP<float>(beta), CP<TM>(Tm), CP<TM>(dvt), MP<TI>(dv), MP<TM>(dT),
              MP<float>(dbv), T, H, N, V);
    else
        fz_go(prep_bwd_v<TC, TI>, SM_B2V, grid, st, CP<TI>(v), CP<float>(beta), CP<TM>(Tm), CP<TM>(dvt), MP<TI>(dv), MP<TM>(dT),
              MP<float>(dbv), T, H, N, V);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if constexpr (TC == 2)
        fz_go(prep_bwd_b2<TI>, SM_B2B2, grid, st, CP<TI>(k), CP<float>(beta), CP<float>(gcs), CP<TM>(Tm), CP<TM>(dw),
              CP<TM>(dkd), CP<float>(dlast), CP<TM>(dT), CP<TM>(dkp), CP<float>(dgcp), CP<float>(dbv), MP<TI>(dk),
              MP<float>(dbeta), MP<float>(dg), T, H, N);
    else
        fz_go(prep_bwd_b<TC, TI>, SM_B2B, grid, st, CP<TI>(k), CP<float>(beta), CP<float>(gcs), CP<TM>(Tm), CP<TM>(dw),
              CP<TM>(dkd), CP<float>(dlast), CP<TM>(dT), CP<TM>(dkp), CP<float>(dgcp), CP<float>(dbv), MP<TI>(dk),
              MP<float>(dbeta), MP<float>(dg), T, H, N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ritorna {dq, dk, dv, dbeta, dg, ds0}
std::vector<torch::Tensor> fused_backward(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor beta,
                                          torch::Tensor Tm, torch::Tensor gcs, torch::Tensor attn, torch::Tensor sst,
                                          torch::Tensor vnew, torch::Tensor w, torch::Tensor kd, torch::Tensor last,
                                          torch::Tensor dO, c10::optional<torch::Tensor> ds_fin, double scale, int64_t mode,
                                          c10::optional<torch::Tensor> sid, int64_t nseq) {
    CHECK_TI(q); CHECK_TI(k); CHECK_TI(v); CHECK_IN(beta); CHECK_TI(dO);
    TORCH_CHECK(dO.scalar_type() == q.scalar_type(), "dO dello stesso tipo di q");
    TORCH_CHECK(mode >= 0 && mode <= 2, "mode: 0 fp32, 1 tf32, 2 bf16");
    TORCH_CHECK(Tm.scalar_type() == (mode ? torch::kBFloat16 : torch::kFloat32), "tensori salvati di un altro tipo (mode)");
    const int B = q.size(0), T = q.size(1), H = q.size(2), V = v.size(3);
    const int N = (T + FZ_C - 1) / FZ_C, BH = B * H;
    auto of = beta.options(), om = Tm.options();
    auto dvext = torch::empty({BH, N, 64, V}, om), dsst = torch::empty_like(dvext);
    auto dq = torch::empty_like(q), dkp = torch::empty({BH, N, 64, 64}, om), dgcp = torch::empty({BH, N, 64}, of);
    const int* sidp = sid_check(sid, B, N, nseq);
    auto dvt = torch::empty_like(dvext), dsnext = torch::empty_like(dvext), ds0 = torch::empty({nseq * BH, 64, V}, of);
    auto dw = torch::empty({BH, N, 64, 64}, om), dkd = torch::empty_like(dw), dlast = torch::empty({BH, N}, of);
    auto dv = torch::empty_like(v), dT = torch::empty_like(dw), dbv = torch::empty({BH, N, 64}, of);
    auto dk = torch::empty_like(k), dbeta = torch::empty_like(beta), dg = torch::empty_like(beta);
    const float* dsfp = nullptr;
    if (ds_fin.has_value() && ds_fin->defined()) {
        CHECK_IN(*ds_fin); TORCH_CHECK(ds_fin->numel() == nseq * BH * 64 * V, "ds_fin: [n_seq·B, H, 64, V]");
        dsfp = ds_fin->data_ptr<float>();
    }
    fz_dispatch(q.scalar_type(), [&](auto tag) {
        using TI = decltype(tag);
#define BWD_ARGS q, k, v, beta, Tm, gcs, attn, sst, vnew, w, kd, last, dO, dsfp, dvext, dsst, dq, dkp, \
                 dgcp, dvt, dsnext, ds0, dw, dkd, dlast, dv, dT, dbv, dk, dbeta, dg, T, H, N, V, (float)scale, sidp
        if (mode == 2) fused_bwd_impl<2, TI>(BWD_ARGS);
        else if (mode == 1) fused_bwd_impl<1, TI>(BWD_ARGS);
        else fused_bwd_impl<0, TI>(BWD_ARGS);
#undef BWD_ARGS
    });
    return {dq, dk, dv, dbeta, dg, ds0.view({nseq * B, H, 64, V})};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("recurrent_fwd", &recurrent_fwd, "Gated DeltaNet ricorrente (forward, CUDA)",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("beta"), py::arg("g"),
          py::arg("s0") = py::none(), py::arg("scale") = 1.0, py::arg("out_state") = false);
    m.def("recurrent_fwd_train", &recurrent_fwd_train, "forward con checkpoint per il training");
    m.def("recurrent_bwd", &recurrent_bwd, "backward della forma ricorrente");
    m.def("statepass_forward", &statepass_forward, "forma a blocchi: passaggio di stato (forward)");
    m.def("statepass_backward", &statepass_backward, "forma a blocchi: passaggio di stato (backward)");
    m.def("fused_forward", &fused_forward, "forma a blocchi fusa (forward)");
    m.def("fused_backward", &fused_backward, "forma a blocchi fusa (backward)");
}
