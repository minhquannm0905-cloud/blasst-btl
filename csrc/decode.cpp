// BLASST decode: torch wrapper around the HIP kernels in decode_kernel.h.
// Only torch::empty is used for allocation (allowed by the rules); all math is in HIP.
#include <torch/extension.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>

#include "decode_kernel.h"

using torch::Tensor;

// ---------------------------------------------------------------------------
// Decode configuration. blasst.cpp reports these values in config(), so the grader's
// emulator runs with exactly what the kernel does.
// ---------------------------------------------------------------------------
static constexpr int kDecodeBc = 64;         // keys per tile (one page)
static constexpr bool kDecodeSeedFirst = true;

int64_t decode_cfg_bc() { return kDecodeBc; }
bool decode_cfg_seed_first_tile() { return kDecodeSeedFirst; }

// Enough workgroups to fill the 104 CUs (~16 per CU), but at least 16 tiles per split.
int64_t decode_cfg_num_splits(int64_t B, int64_t Hq, int64_t Hkv, int64_t L) {
    (void)Hq;
    const int64_t T = std::max<int64_t>(1, (L + kDecodeBc - 1) / kDecodeBc);
    const int64_t units = std::max<int64_t>(1, B * Hkv);
    const int64_t want = (16 * 104 + units - 1) / units;
    return std::max<int64_t>(1, std::min<int64_t>(want, T / 16));
}

#define HIP_CHECK(cmd)                                                              \
    do {                                                                            \
        hipError_t e_ = (cmd);                                                      \
        TORCH_CHECK(e_ == hipSuccess, "HIP error: ", hipGetErrorString(e_), " at ", \
                    __FILE__, ":", __LINE__);                                       \
    } while (0)

template <int G>
static void launch_decode(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache,
                          const Tensor& block_tables, const Tensor& seq_lens, Tensor& out,
                          Tensor& part_o, Tensor& part_ml, unsigned long long* stats, int64_t ns,
                          float qscale, float a) {
    const int B = int(q.size(0));
    const int Hkv = int(k_cache.size(2));
    const int max_pages = int(block_tables.size(1));
    const dim3 grid{unsigned(ns), unsigned(Hkv), unsigned(B)};
    const dim3 block(blasst_dec::NT);
    auto qp = reinterpret_cast<const uint16_t*>(q.data_ptr());
    auto kp = reinterpret_cast<const uint16_t*>(k_cache.data_ptr());
    auto vp = reinterpret_cast<const uint16_t*>(v_cache.data_ptr());
    auto bt = block_tables.data_ptr<int>();
    auto sl = seq_lens.data_ptr<int>();
    auto op = reinterpret_cast<uint16_t*>(out.data_ptr());
    float* po = ns > 1 ? part_o.data_ptr<float>() : nullptr;
    float* pml = ns > 1 ? part_ml.data_ptr<float>() : nullptr;
    const int seed = kDecodeSeedFirst ? 1 : 0;
    if (stats) {
        hipLaunchKernelGGL((blasst_dec::decode_split_kernel<G, kDecodeBc, true>), grid, block, 0, 0,
                           qp, kp, vp, bt, sl, op, po, pml, stats, Hkv, max_pages, qscale, a, seed);
    } else {
        hipLaunchKernelGGL((blasst_dec::decode_split_kernel<G, kDecodeBc, false>), grid, block, 0, 0,
                           qp, kp, vp, bt, sl, op, po, pml, stats, Hkv, max_pages, qscale, a, seed);
    }
    HIP_CHECK(hipGetLastError());
    if (ns > 1) {
        const int Hq = int(q.size(1));
        hipLaunchKernelGGL(blasst_dec::decode_combine_kernel, dim3(unsigned(B * Hq)),
                           dim3(blasst_dec::HD), 0, 0, po, pml, op, int(ns));
        HIP_CHECK(hipGetLastError());
    }
}

Tensor decode_hip(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache,
                  const Tensor& block_tables, const Tensor& seq_lens, double scale,
                  double threshold_scale_factor, c10::optional<Tensor> stats) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kBFloat16 && q.is_contiguous(), "q: bf16 GPU contiguous");
    TORCH_CHECK(k_cache.scalar_type() == torch::kBFloat16 && k_cache.is_contiguous(), "k_cache: bf16 contiguous");
    TORCH_CHECK(v_cache.scalar_type() == torch::kBFloat16 && v_cache.is_contiguous(), "v_cache: bf16 contiguous");
    TORCH_CHECK(block_tables.scalar_type() == torch::kInt && block_tables.is_contiguous(), "block_tables: int32");
    TORCH_CHECK(seq_lens.scalar_type() == torch::kInt && seq_lens.is_cuda(), "seq_lens: int32 on the GPU");
    TORCH_CHECK(q.size(2) == blasst_dec::HD, "head dim must be 128");
    TORCH_CHECK(k_cache.size(1) == blasst_dec::PAGE, "page size must be 64");

    const int64_t B = q.size(0), Hq = q.size(1), D = q.size(2);
    const int64_t Hkv = k_cache.size(2), G = Hq / Hkv;
    const int64_t Lmax = block_tables.size(1) * blasst_dec::PAGE;
    const int64_t ns = decode_cfg_num_splits(B, Hq, Hkv, Lmax);

    Tensor out = torch::empty({B, Hq, D}, q.options());
    Tensor part_o, part_ml;
    if (ns > 1) {
        auto fopts = q.options().dtype(torch::kFloat);
        part_o = torch::empty({B, Hq, ns, D}, fopts);
        part_ml = torch::empty({B, Hq, ns, 2}, fopts);
    }
    unsigned long long* st = nullptr;
    if (stats.has_value()) {
        TORCH_CHECK(stats->scalar_type() == torch::kLong && stats->is_cuda() && stats->numel() >= 2,
                    "stats: int64[2] on the GPU");
        st = reinterpret_cast<unsigned long long*>(stats->data_ptr<int64_t>());
    }
    const float qscale = float(scale) * blasst_dec::kLog2e;
    const float a = float(threshold_scale_factor);

    switch (G) {
        case 4: launch_decode<4>(q, k_cache, v_cache, block_tables, seq_lens, out, part_o, part_ml, st, ns, qscale, a); break;
        case 8: launch_decode<8>(q, k_cache, v_cache, block_tables, seq_lens, out, part_o, part_ml, st, ns, qscale, a); break;
        case 16: launch_decode<16>(q, k_cache, v_cache, block_tables, seq_lens, out, part_o, part_ml, st, ns, qscale, a); break;
        case 32: launch_decode<32>(q, k_cache, v_cache, block_tables, seq_lens, out, part_o, part_ml, st, ns, qscale, a); break;
        default: TORCH_CHECK(false, "unsupported G = Hq / Hkv = ", G, " (supported: 4, 8, 16, 32)");
    }
    return out;
}
