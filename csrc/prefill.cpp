// BLASST prefill: torch wrapper around the HIP kernel in prefill_kernel.h.
#include <torch/extension.h>
#include <hip/hip_runtime.h>

#include <cmath>

#include "prefill_kernel.h"

using torch::Tensor;

static constexpr int kPrefillWavesPerBlock = 4;  // 4 query heads of one KV head per workgroup

int64_t prefill_cfg_br() { return blasst_pre::PBR; }
int64_t prefill_cfg_bc() { return blasst_pre::PBC; }
int64_t prefill_cfg_vote_rows() { return blasst_pre::PBR; }

Tensor prefill_hip(const Tensor& q, const Tensor& k, const Tensor& v, double scale,
                   double threshold_scale_factor, c10::optional<Tensor> stats) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kBFloat16 && q.is_contiguous(), "q: bf16 GPU contiguous");
    TORCH_CHECK(k.scalar_type() == torch::kBFloat16 && k.is_contiguous(), "k: bf16 contiguous");
    TORCH_CHECK(v.scalar_type() == torch::kBFloat16 && v.is_contiguous(), "v: bf16 contiguous");
    TORCH_CHECK(q.size(3) == blasst_dec::HD, "head dim must be 128");
    const int64_t B = q.size(0), L = q.size(1), Hq = q.size(2), Hkv = k.size(2);
    const int64_t G = Hq / Hkv;
    const int wpb = kPrefillWavesPerBlock;
    TORCH_CHECK(G % wpb == 0, "prefill: Hq / Hkv must be a multiple of ", wpb);

    Tensor out = torch::empty_like(q);
    const double a = threshold_scale_factor;
    const float lnl2 = (a == 0.0 || a >= double(L)) ? -INFINITY : float(std::log2(a / double(L)));
    const float qscale = float(scale) * blasst_dec::kLog2e;

    const int nrb = int((L + blasst_pre::PBR - 1) / blasst_pre::PBR);
    const dim3 grid{unsigned(nrb), unsigned(Hq / wpb), unsigned(B)};
    const dim3 block{unsigned(64 * wpb)};
    auto qp = reinterpret_cast<const uint16_t*>(q.data_ptr());
    auto kp = reinterpret_cast<const uint16_t*>(k.data_ptr());
    auto vp = reinterpret_cast<const uint16_t*>(v.data_ptr());
    auto op = reinterpret_cast<uint16_t*>(out.data_ptr());
    if (stats.has_value()) {
        TORCH_CHECK(stats->scalar_type() == torch::kLong && stats->is_cuda() && stats->numel() >= 2,
                    "stats: int64[2] on the GPU");
        auto st = reinterpret_cast<unsigned long long*>(stats->data_ptr<int64_t>());
        hipLaunchKernelGGL((blasst_pre::prefill_kernel<true>), grid, block, 0, 0, qp, kp, vp, op, st,
                           int(L), int(Hq), int(Hkv), qscale, lnl2);
    } else {
        hipLaunchKernelGGL((blasst_pre::prefill_kernel<false>), grid, block, 0, 0, qp, kp, vp, op,
                           (unsigned long long*)nullptr, int(L), int(Hq), int(Hkv), qscale, lnl2);
    }
    const hipError_t e = hipGetLastError();
    TORCH_CHECK(e == hipSuccess, "HIP error: ", hipGetErrorString(e));
    return out;
}
