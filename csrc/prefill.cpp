// BLASST prefill: torch wrapper around the HIP kernel in prefill_kernel.h.
#include <torch/extension.h>
#include <hip/hip_runtime.h>

#include <cmath>

#include "prefill_kernel.h"

using torch::Tensor;


int64_t prefill_cfg_br() { return blasst_pre::PBR; }
int64_t prefill_cfg_bc() { return blasst_pre::PBC; }
int64_t prefill_cfg_vote_rows() { return blasst_pre::PBR; }

template <int WPB>
static void launch_prefill(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out,
                           unsigned long long* st, float qscale, float lnl2) {
    const int B = int(q.size(0)), L = int(q.size(1)), Hq = int(q.size(2)), Hkv = int(k.size(2));
    const int nrb = (L + blasst_pre::PBR - 1) / blasst_pre::PBR;
    // dense (nothing can be skipped): balance first; sparse: L2 locality first (measured)
    const int rows_major = (lnl2 == -INFINITY) ? 1 : 0;
    const dim3 grid = rows_major ? dim3{unsigned(Hq / WPB), unsigned(nrb), unsigned(B)}
                                 : dim3{unsigned(nrb), unsigned(Hq / WPB), unsigned(B)};
    const dim3 block{unsigned(64 * WPB)};
    auto qp = reinterpret_cast<const uint16_t*>(q.data_ptr());
    auto kp = reinterpret_cast<const uint16_t*>(k.data_ptr());
    auto vp = reinterpret_cast<const uint16_t*>(v.data_ptr());
    auto op = reinterpret_cast<uint16_t*>(out.data_ptr());
    if (st) {
        hipLaunchKernelGGL((blasst_pre::prefill_kernel<WPB, true>), grid, block, 0, 0, qp, kp, vp, op,
                           st, L, Hq, Hkv, qscale, lnl2, rows_major);
    } else {
        hipLaunchKernelGGL((blasst_pre::prefill_kernel<WPB, false>), grid, block, 0, 0, qp, kp, vp, op,
                           st, L, Hq, Hkv, qscale, lnl2, rows_major);
    }
    const hipError_t e = hipGetLastError();
    TORCH_CHECK(e == hipSuccess, "HIP error: ", hipGetErrorString(e));
}

Tensor prefill_hip(const Tensor& q, const Tensor& k, const Tensor& v, double scale,
                   double threshold_scale_factor, c10::optional<Tensor> stats) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kBFloat16 && q.is_contiguous(), "q: bf16 GPU contiguous");
    TORCH_CHECK(k.scalar_type() == torch::kBFloat16 && k.is_contiguous(), "k: bf16 contiguous");
    TORCH_CHECK(v.scalar_type() == torch::kBFloat16 && v.is_contiguous(), "v: bf16 contiguous");
    TORCH_CHECK(q.size(3) == blasst_dec::HD, "head dim must be 128");
    const int64_t L = q.size(1), Hq = q.size(2), Hkv = k.size(2);
    const int64_t G = Hq / Hkv;
    TORCH_CHECK(G % 4 == 0, "prefill: Hq / Hkv must be a multiple of 4");

    Tensor out = torch::empty_like(q);
    const double a = threshold_scale_factor;
    const float lnl2 = (a == 0.0 || a >= double(L)) ? -INFINITY : float(std::log2(a / double(L)));
    const float qscale = float(scale) * blasst_dec::kLog2e;
    unsigned long long* st = nullptr;
    if (stats.has_value()) {
        TORCH_CHECK(stats->scalar_type() == torch::kLong && stats->is_cuda() && stats->numel() >= 2,
                    "stats: int64[2] on the GPU");
        st = reinterpret_cast<unsigned long long*>(stats->data_ptr<int64_t>());
    }
#if PREFILL_VARIANT == 2 || PREFILL_VARIANT == 4
    if (G % 8 == 0) {
        launch_prefill<8>(q, k, v, out, st, qscale, lnl2);
        return out;
    }
#endif
    launch_prefill<4>(q, k, v, out, st, qscale, lnl2);
    return out;
}
