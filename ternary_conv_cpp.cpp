#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <vector>
#include <algorithm>
#include <cstdlib>

// Pull the conv primitive (weight packing, patch collection) into this TU.
#include "ggml.cpp"

// ---------------------------------------------------------------------------
// direct_parallel_forward
//
// Bit-packed add/sub kernel using NEON (Apple Silicon) or AVX2.
// Weights stay packed (2 bits/weight = 93.75% smaller than float32).
// No weight expansion, no im2col, no scatter.
// ---------------------------------------------------------------------------
static void direct_parallel_forward(
    const float*   x_ptr,
    const uint8_t* pw_ptr,
    const uint8_t* nw_ptr,
    float*         out_ptr,
    float          scalef,
    const float*   bias_ptr,
    int N, int IC, int H_in, int W_in,
    int OC, int KH, int KW,
    int stride, int padding,
    int Ho, int Wo, int patch)
{
    const int64_t M    = (int64_t)N * Ho * Wo;
    const int64_t HoWo = (int64_t)Ho * Wo;

    // Target 4 tasks per thread for load balancing; minimum 1 so even tiny
    // layers (e.g. conv4 at batch=1: M=64, 8 threads → grain=2, 32 tasks)
    // keep all threads busy instead of stalling on the old min-16 floor.
    const int64_t nthreads = std::max((int64_t)1, (int64_t)at::get_num_threads());
    const int64_t grain    = std::max((int64_t)1, M / (nthreads * 4));

    at::parallel_for(0, M, grain,
        [&](int64_t gstart, int64_t gend) {
            // One patch buffer per thread (not per task) — allocated once on
            // first use, resized if a later layer has a larger patch.
            thread_local std::vector<float> patch_buf;
            if ((int)patch_buf.size() < patch) patch_buf.resize(patch);
            int64_t pos = gstart;
            while (pos < gend) {
                const int     n     = (int)(pos / HoWo);
                const int     hw_lo = (int)(pos % HoWo);
                // Clamp slice to image boundary so we don't cross into n+1.
                const int64_t n_end = ((int64_t)n + 1) * HoWo;
                const int     hw_hi = (int)(std::min(gend, n_end)
                                            - (int64_t)n * HoWo);

                ggml_bitnet_conv2d_f32_slice(
                    x_ptr, pw_ptr, nw_ptr, out_ptr, scalef,
                    n, IC, H_in, W_in, OC, KH, KW, stride, padding,
                    Ho, Wo, hw_lo, hw_hi, patch_buf.data());

                if (bias_ptr) {
                    for (int hw = hw_lo; hw < hw_hi; hw++) {
                        float* b = out_ptr
                                   + ((int64_t)n * OC * Ho + hw / Wo) * Wo
                                   + hw % Wo;
                        for (int oc = 0; oc < OC; oc++)
                            b[(int64_t)oc * Ho * Wo] += bias_ptr[oc];
                    }
                }
                pos += hw_hi - hw_lo;
            }
        });
}

// ---------------------------------------------------------------------------
// forward_bitnet — unified NEON/AVX2 add/sub path, no weight expansion
// ---------------------------------------------------------------------------

torch::Tensor forward_bitnet(
    torch::Tensor                x,
    torch::Tensor                pos_weight,
    torch::Tensor                neg_weight,
    double                       scale_inv,
    c10::optional<torch::Tensor> bias,
    int IC, int OC, int KH, int KW,
    int stride, int padding,
    c10::optional<torch::Tensor> /*unused*/ = c10::nullopt)
{
    TORCH_CHECK(x.dtype()          == torch::kFloat32, "x must be float32");
    TORCH_CHECK(pos_weight.dtype() == torch::kUInt8,   "pos_weight must be uint8");
    TORCH_CHECK(neg_weight.dtype() == torch::kUInt8,   "neg_weight must be uint8");
    TORCH_CHECK(x.dim() == 4, "x must be 4-D [N, IC, H_in, W_in]");

    if (!x.is_contiguous())          x          = x.contiguous();
    if (!pos_weight.is_contiguous()) pos_weight = pos_weight.contiguous();
    if (!neg_weight.is_contiguous()) neg_weight = neg_weight.contiguous();

    const int N    = (int)x.size(0);
    const int H_in = (int)x.size(2);
    const int W_in = (int)x.size(3);
    const int Ho   = (H_in + 2 * padding - KH) / stride + 1;
    const int Wo   = (W_in + 2 * padding - KW) / stride + 1;
    const int patch = IC * KH * KW;

    auto out = torch::empty({N, OC, Ho, Wo}, x.options());

    const float*   x_ptr   = x.data_ptr<float>();
    const uint8_t* pw_ptr  = pos_weight.data_ptr<uint8_t>();
    const uint8_t* nw_ptr  = neg_weight.data_ptr<uint8_t>();
    float*         out_ptr = out.data_ptr<float>();
    const float    scalef  = (float)scale_inv;

    const float* bias_ptr = nullptr;
    if (bias.has_value()) {
        TORCH_CHECK(bias->dim() == 1 && (int)bias->size(0) == OC,
                    "bias must be 1-D with size OC");
        if (!bias->is_contiguous()) *bias = bias->contiguous();
        bias_ptr = bias->data_ptr<float>();
    }

    direct_parallel_forward(x_ptr, pw_ptr, nw_ptr, out_ptr, scalef, bias_ptr,
                            N, IC, H_in, W_in, OC, KH, KW,
                            stride, padding, Ho, Wo, patch);
    return out;
}

// ---------------------------------------------------------------------------
// pack_ternary_conv
// ---------------------------------------------------------------------------
std::tuple<torch::Tensor, torch::Tensor> pack_ternary_conv(
    torch::Tensor w,
    int OC, int IC, int KH, int KW)
{
    TORCH_CHECK(w.dtype() == torch::kFloat32, "w must be float32");
    if (!w.is_contiguous()) w = w.contiguous();

    const int patch   = IC * KH * KW;
    const int w_bytes = (patch + 7) / 8;

    auto pos_w = torch::zeros({OC * w_bytes}, torch::dtype(torch::kUInt8));
    auto neg_w = torch::zeros({OC * w_bytes}, torch::dtype(torch::kUInt8));

    ggml_bitnet_pack_ternary_conv(
        w.data_ptr<float>(),
        pos_w.data_ptr<uint8_t>(),
        neg_w.data_ptr<uint8_t>(),
        OC, IC, KH, KW);

    return {pos_w, neg_w};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward_bitnet",    &forward_bitnet,
          "Ternary-weight 2-D convolution — NEON/AVX2 bit-packed add/sub",
          py::arg("x"), py::arg("pos_weight"), py::arg("neg_weight"),
          py::arg("scale_inv"), py::arg("bias"),
          py::arg("IC"), py::arg("OC"), py::arg("KH"), py::arg("KW"),
          py::arg("stride"), py::arg("padding"),
          py::arg("w_f32") = py::none());

    m.def("pack_ternary_conv", &pack_ternary_conv,
          "Pack float ternary weights [OC,IC,KH,KW] into (pos_uint8, neg_uint8)",
          py::arg("w"), py::arg("OC"), py::arg("IC"), py::arg("KH"), py::arg("KW"));
}
