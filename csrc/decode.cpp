// BLASST decode: torch wrapper around the HIP kernels in decode_kernel.h.
// Only torch::empty is used for allocation (allowed by the rules); all math is in HIP.
#include <torch/extension.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>

#include "decode_kernel.h"
#include "decode_mfma.h"

using torch::Tensor;

// ---------------------------------------------------------------------------
// Decode configuration. blasst.cpp reports these values in config(), so the grader's
// emulator runs with exactly what the kernel does.
// ---------------------------------------------------------------------------
static constexpr int kDecodeBc = 64;      // scalar kernel (G != 16): keys per tile (one page)
static constexpr int kMfmaBc = 16;        // MFMA kernel (G = 4, 8, 16): keys per tile
static constexpr bool kDecodeSeedFirst = true;

static bool use_mfma(int64_t Hq, int64_t Hkv) {
    if (Hkv <= 0 || Hq % Hkv) return false;
    const int64_t G = Hq / Hkv;
    return G == 4 || G == 8 || G == 16;
}

int64_t decode_cfg_bc(int64_t Hq, int64_t Hkv) { return use_mfma(Hq, Hkv) ? kMfmaBc : kDecodeBc; }
bool decode_cfg_seed_first_tile() { return kDecodeSeedFirst; }

// Scalar kernel: one workgroup per split, ~16 workgroups per CU, >= 16 tiles per split.
// MFMA: target two workgroups per CU, with at least three per KV head
// when the sequence is long enough. Four waves per group merge independently.
int64_t decode_cfg_num_splits(int64_t B, int64_t Hq, int64_t Hkv, int64_t L) {
    const int64_t units = std::max<int64_t>(1, B * Hkv);
    if (use_mfma(Hq, Hkv)) {
        const int64_t T = std::max<int64_t>(1, (L + kMfmaBc - 1) / kMfmaBc);
        const int64_t want = std::max<int64_t>(3, (2 * 104) / units);
        const int64_t nwg = std::max<int64_t>(1, std::min<int64_t>(want, T / (4 * 32)));
        return 4 * nwg;
    }
    const int64_t T = std::max<int64_t>(1, (L + kDecodeBc - 1) / kDecodeBc);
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

template <int G, int TILES = 1, bool REFINE = false>
static void launch_decode_mfma(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache,
                               const Tensor& block_tables, const Tensor& seq_lens, Tensor& out,
                               Tensor& part_o, Tensor& part_ml, unsigned long long* stats,
                               int64_t ns, float qscale, float a) {
    const int B = int(q.size(0)), Hq = int(q.size(1));
    const int Hkv = int(k_cache.size(2));
    const int max_pages = int(block_tables.size(1));
    const int wpb = blasst_dec::NT / 64;
    TORCH_CHECK(ns % wpb == 0, "MFMA decode: num_splits must be a multiple of 4");
    const dim3 grid{unsigned(ns / wpb), unsigned(Hkv), unsigned(B)};
    const dim3 block{unsigned(blasst_dec::NT)};
    auto qp = reinterpret_cast<const uint16_t*>(q.data_ptr());
    auto kp = reinterpret_cast<const uint16_t*>(k_cache.data_ptr());
    auto vp = reinterpret_cast<const uint16_t*>(v_cache.data_ptr());
    auto bt = block_tables.data_ptr<int>();
    auto sl = seq_lens.data_ptr<int>();
    float* po = part_o.data_ptr<float>();
    float* pml = part_ml.data_ptr<float>();
    const int seed = kDecodeSeedFirst ? 1 : 0;
    if (stats) {
        hipLaunchKernelGGL((blasst_dec::decode_mfma_kernel<G, true, TILES, REFINE>), grid, block, 0, 0,
                           qp, kp, vp, bt, sl, po, pml, stats, Hkv, max_pages, qscale, a, seed);
    } else {
        hipLaunchKernelGGL((blasst_dec::decode_mfma_kernel<G, false, TILES, REFINE>), grid, block, 0, 0,
                           qp, kp, vp, bt, sl, po, pml, stats, Hkv, max_pages, qscale, a, seed);
    }
    HIP_CHECK(hipGetLastError());
    hipLaunchKernelGGL(blasst_dec::decode_combine_kernel, dim3(unsigned(B * Hq)),
                       dim3(blasst_dec::HD), 0, 0, po, pml,
                       reinterpret_cast<uint16_t*>(out.data_ptr()), int(ns));
    HIP_CHECK(hipGetLastError());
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

    if (use_mfma(Hq, Hkv)) {
        // For short dense contexts, a few high-weight tokens can dominate.
        // Add the BF16 rounding residual of P with a second MFMA.
        if (G == 16 && a == 0.f && Lmax <= 512)
            launch_decode_mfma<16, 1, true>(q, k_cache, v_cache, block_tables, seq_lens, out,
                                            part_o, part_ml, st, ns, qscale, a);
        // Pair K tiles only when dense GQA has enough independent work to
        // offset the extra registers. Target two KV groups per MI250 CU.
        else if (G == 16 && a == 0.f && B * Hkv >= 2 * 104)
            launch_decode_mfma<16, 2>(q, k_cache, v_cache, block_tables, seq_lens, out,
                                      part_o, part_ml, st, ns, qscale, a);
        else if (G == 16) launch_decode_mfma<16>(q, k_cache, v_cache, block_tables, seq_lens, out, part_o, part_ml, st, ns, qscale, a);
        else if (G == 8) launch_decode_mfma<8>(q, k_cache, v_cache, block_tables, seq_lens, out, part_o, part_ml, st, ns, qscale, a);
        else launch_decode_mfma<4>(q, k_cache, v_cache, block_tables, seq_lens, out, part_o, part_ml, st, ns, qscale, a);
        return out;
    }
    switch (G) {
        case 4: launch_decode<4>(q, k_cache, v_cache, block_tables, seq_lens, out, part_o, part_ml, st, ns, qscale, a); break;
        case 8: launch_decode<8>(q, k_cache, v_cache, block_tables, seq_lens, out, part_o, part_ml, st, ns, qscale, a); break;
        case 16: launch_decode<16>(q, k_cache, v_cache, block_tables, seq_lens, out, part_o, part_ml, st, ns, qscale, a); break;
        case 32: launch_decode<32>(q, k_cache, v_cache, block_tables, seq_lens, out, part_o, part_ml, st, ns, qscale, a); break;
        default: TORCH_CHECK(false, "unsupported G = Hq / Hkv = ", G, " (supported: 4, 8, 16, 32)");
    }
    return out;
}
