// gdnc_ext.cu — il "ponte" tra PyTorch e il kernel: riceve tensori torch, controlla forme e tipi, lancia il kernel.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include "gdnc_kernel.cuh"
#include "gdnc_bwd_kernel.cuh"
#include "gdnc_chunk.cuh"         // forma a blocchi: passaggio di stato
#include "gdnc_fused.cuh"         // forma a blocchi con le parti parallele fuse
#include "gdnc_opt.cuh"          // kernel ottimizzati (usati quando K ≤ 128 e V ≤ 128)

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
    TORCH_CHECK(K <= 128, "GDNC supporta K fino a 128");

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
    if (gdnc_opt_ok(K, V))
        gdnc_fwd_opt_launch(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), beta.data_ptr<float>(),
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
    TORCH_CHECK(K <= 128, "GDNC supporta K fino a 128");
    const float* s0p = nullptr;
    if (s0.has_value() && s0->defined()) { CHECK_IN(*s0); s0p = s0->data_ptr<float>(); }
    const int nseg = (T + GDNC_CK - 1) / GDNC_CK;
    auto o = torch::empty({B, T, H, V}, v.options());
    auto s_out = torch::empty({B, H, K, V}, v.options());
    const bool opt = gdnc_opt_ok(K, V);
    auto ckpt = opt ? torch::empty({B * H, nseg, gdnc_slot(K, V)}, v.options())
                    : torch::empty({B * H, nseg, K, V}, v.options());
    if (opt)
        gdnc_fwd_opt_launch(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), beta.data_ptr<float>(),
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
    const bool opt = gdnc_opt_ok(K, V);
    auto buf = opt ? torch::empty({B * H, GDNC_CK, gdnc_slot(K, V)}, v.options())
                   : torch::empty({B * H, GDNC_CK, K, V}, v.options());
    if (opt)
        gdnc_bwd_opt_launch(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), beta.data_ptr<float>(),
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
    TORCH_CHECK(u.size(2) == GDNC_C && w.size(2) == GDNC_C, "blocchi da 64 token");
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
// ritorna {o, s_fin, T, γ, attn, Sst, v_new, w, kd, last}  (tutto tranne o e s_fin serve al backward)
std::vector<torch::Tensor> fused_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor beta,
                                         torch::Tensor g, c10::optional<torch::Tensor> s0, double scale, bool tc) {
    CHECK_IN(q); CHECK_IN(k); CHECK_IN(v); CHECK_IN(beta); CHECK_IN(g);
    const int B = q.size(0), T = q.size(1), H = q.size(2), K = q.size(3), V = v.size(3);
    TORCH_CHECK(fused_ok(K, V), "forma fusa: K = 64 e V multiplo di 32");
    const int N = (T + FZ_C - 1) / FZ_C, BH = B * H;
    auto op = q.options();
    auto Tm = torch::empty({BH, N, 64, 64}, op), gcs = torch::empty({BH, N, 64}, op);
    auto u = torch::empty({BH, N, 64, V}, op), w = torch::empty({BH, N, 64, 64}, op), kd = torch::empty_like(w);
    auto last = torch::empty({BH, N}, op), attn = torch::empty({BH, N, 64, 64}, op);
    auto sst = torch::empty({BH, N, 64, V}, op), vnew = torch::empty_like(u), sfin = torch::empty({BH, 64, V}, op);
    auto o = torch::empty({B, T, H, V}, op);
    const float* s0p = nullptr;
    if (s0.has_value() && s0->defined()) { CHECK_IN(*s0); s0p = s0->data_ptr<float>(); }
    auto st = at::cuda::getCurrentCUDAStream();
    const dim3 grid(N, BH);
    FZ_LAUNCH(prep_fwd, gdnc_fz::SM_F1, k.data_ptr<float>(), v.data_ptr<float>(), beta.data_ptr<float>(), g.data_ptr<float>(),
              Tm.data_ptr<float>(), gcs.data_ptr<float>(), u.data_ptr<float>(), w.data_ptr<float>(), kd.data_ptr<float>(),
              last.data_ptr<float>(), T, H, N, V);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    statepass_fwd_launch(u.data_ptr<float>(), w.data_ptr<float>(), kd.data_ptr<float>(), last.data_ptr<float>(), s0p,
                         vnew.data_ptr<float>(), sst.data_ptr<float>(), sfin.data_ptr<float>(), BH, N, 64, V, st);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    FZ_LAUNCH(out_fwd, gdnc_fz::SM_F2, q.data_ptr<float>(), k.data_ptr<float>(), gcs.data_ptr<float>(), sst.data_ptr<float>(),
              vnew.data_ptr<float>(), o.data_ptr<float>(), attn.data_ptr<float>(), T, H, N, V, (float)scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {o, sfin.view({B, H, 64, V}), Tm, gcs, attn, sst, vnew, w, kd, last};
}

// ritorna {dq, dk, dv, dbeta, dg, ds0}
std::vector<torch::Tensor> fused_backward(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor beta,
                                          torch::Tensor Tm, torch::Tensor gcs, torch::Tensor attn, torch::Tensor sst,
                                          torch::Tensor vnew, torch::Tensor w, torch::Tensor kd, torch::Tensor last,
                                          torch::Tensor dO, c10::optional<torch::Tensor> ds_fin, double scale, bool tc) {
    CHECK_IN(q); CHECK_IN(k); CHECK_IN(v); CHECK_IN(beta); CHECK_IN(dO);
    const int B = q.size(0), T = q.size(1), H = q.size(2), V = v.size(3);
    const int N = (T + FZ_C - 1) / FZ_C, BH = B * H;
    auto op = q.options();
    auto dvext = torch::empty({BH, N, 64, V}, op), dsst = torch::empty_like(dvext);
    auto dq = torch::empty_like(q), dkp = torch::empty({BH, N, 64, 64}, op), dgcp = torch::empty({BH, N, 64}, op);
    auto dvt = torch::empty_like(dvext), dsnext = torch::empty_like(dvext), ds0 = torch::empty({BH, 64, V}, op);
    auto dw = torch::empty({BH, N, 64, 64}, op), dkd = torch::empty_like(dw), dlast = torch::empty({BH, N}, op);
    auto dv = torch::empty_like(v), dT = torch::empty_like(dw), dbv = torch::empty({BH, N, 64}, op);
    auto dk = torch::empty_like(k), dbeta = torch::empty_like(beta), dg = torch::empty_like(beta);
    const float* dsfp = nullptr;
    if (ds_fin.has_value() && ds_fin->defined()) { CHECK_IN(*ds_fin); dsfp = ds_fin->data_ptr<float>(); }
    auto st = at::cuda::getCurrentCUDAStream();
    const dim3 grid(N, BH);
    auto P = [](torch::Tensor& x) { return x.data_ptr<float>(); };
    FZ_LAUNCH(out_bwd_a, gdnc_fz::SM_B1A, P(q), P(gcs), P(attn), P(dO), P(dvext), P(dsst), T, H, N, V, (float)scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    FZ_LAUNCH(out_bwd_b, gdnc_fz::SM_B1B, P(q), P(k), P(gcs), P(attn), P(dO), P(sst), P(vnew),
              P(dq), P(dkp), P(dgcp), T, H, N, V, (float)scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    statepass_bwd_launch(P(w), P(kd), P(last), P(dvext), P(dsst), dsfp, P(dvt), P(dsnext), P(ds0), BH, N, 64, V, st);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    FZ_LAUNCH(prep_bwd_a, gdnc_fz::SM_B2A, P(dvt), P(sst), P(vnew), P(dsnext), P(dw), P(dkd), P(dlast), T, H, N, V);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    FZ_LAUNCH(prep_bwd_v, gdnc_fz::SM_B2V, P(v), P(beta), P(Tm), P(dvt), P(dv), P(dT), P(dbv), T, H, N, V);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    FZ_LAUNCH(prep_bwd_b, gdnc_fz::SM_B2B, P(k), P(beta), P(gcs), P(Tm), P(dw), P(dkd), P(dlast), P(dT), P(dkp), P(dgcp), P(dbv),
              P(dk), P(dbeta), P(dg), T, H, N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dk, dv, dbeta, dg, ds0.view({B, H, 64, V})};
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
