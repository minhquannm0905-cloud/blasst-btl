// Final Project: Sparse Attention with BLASST
// Decode runs HIP kernels (decode.cpp, decode_kernel.h, decode_mfma.h). Prefill is still the
// libtorch starter code and must be replaced by a HIP kernel before submission.
//
// Rules:
//   * Only edit files in csrc/. setup.py compiles every csrc/*.cpp, so you may add
//     more .cpp files and headers (#include them). Keep exactly one PYBIND11_MODULE.
//   * No 3rd-party kernels or libraries (AITER, CK, rocBLAS, torch ops ...).
//     torch::empty / torch::empty_like / torch::zeros are the only torch calls allowed.
//   * blasst_config() must describe what your kernels actually do. The grader
//     emulates exactly that configuration (see blasst_ref.py for the semantics).
//   * If `stats` is given, add (#skipped row-tiles, #total row-tiles) into it.
//     It is None in timed runs: keep the counting off the hot path.

#include <torch/extension.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <limits>

using torch::Tensor;
namespace F = torch::nn::functional;
using torch::indexing::Slice;
using torch::indexing::None;

static constexpr double kNegInf = -std::numeric_limits<double>::infinity();

// ---------------------------------------------------------------------------
// Configuration: what granularity your kernels skip at. Keep it in sync!
// Decode values come from decode.cpp (single source of truth for the HIP kernel).
// ---------------------------------------------------------------------------
int64_t decode_cfg_bc(int64_t Hq, int64_t Hkv);
bool decode_cfg_seed_first_tile();
int64_t decode_cfg_num_splits(int64_t B, int64_t Hq, int64_t Hkv, int64_t L);
Tensor decode_hip(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache,
                  const Tensor& block_tables, const Tensor& seq_lens, double scale,
                  double threshold_scale_factor, c10::optional<Tensor> stats);

static constexpr bool kDecodeGroupHeads = true;
static constexpr int64_t kPrefillBr = 128;
static constexpr int64_t kPrefillBc = 64;
static constexpr int64_t kPrefillVoteRows = 128;

py::dict blasst_config(int64_t B, int64_t Hq, int64_t Hkv, int64_t L) {
    py::dict dec, pre, cfg;
    dec["Bc"] = decode_cfg_bc(Hq, Hkv);
    dec["group_heads"] = kDecodeGroupHeads;
    dec["num_splits"] = decode_cfg_num_splits(B, Hq, Hkv, L);
    dec["seed_first_tile"] = decode_cfg_seed_first_tile();
    pre["Br"] = kPrefillBr;
    pre["Bc"] = kPrefillBc;
    pre["vote_rows"] = kPrefillVoteRows;
    cfg["decode"] = dec;
    cfg["prefill"] = pre;
    return cfg;
}

// ---------------------------------------------------------------------------
// Decode: HIP kernels in decode.cpp / decode_kernel.h
// ---------------------------------------------------------------------------
Tensor blasst_decode(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache,
                     const Tensor& block_tables, const Tensor& seq_lens, double scale,
                     double threshold_scale_factor, c10::optional<Tensor> stats) {
    return decode_hip(q, k_cache, v_cache, block_tables, seq_lens, scale, threshold_scale_factor,
                      stats);
}

// ---------------------------------------------------------------------------
// Prefill (causal, contiguous): q [B, L, Hq, D], k/v [B, L, Hkv, D]
// ---------------------------------------------------------------------------
Tensor blasst_prefill(const Tensor& q, const Tensor& k, const Tensor& v, double scale,
                      double threshold_scale_factor, c10::optional<Tensor> stats) {
    const int64_t B = q.size(0), L = q.size(1), Hq = q.size(2), D = q.size(3);
    const int64_t Hkv = k.size(2), G = Hq / Hkv;
    const int64_t Bc = kPrefillBc, vr = kPrefillVoteRows;
    // lambda = a / L; a == 0 or lambda >= 1 means dense
    const double lnl = (threshold_scale_factor > 0.0 && threshold_scale_factor < double(L))
                           ? std::log(threshold_scale_factor / double(L)) : kNegInf;
    const int64_t row_chunk = std::max<int64_t>(vr, 1024 / vr * vr);
    Tensor out = torch::empty_like(q);
    Tensor skipped = torch::zeros({}, q.options().dtype(torch::kLong));
    Tensor total = torch::zeros({}, q.options().dtype(torch::kLong));
    auto lopts = q.options().dtype(torch::kLong);

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t r0 = 0; r0 < L; r0 += row_chunk) {
            const int64_t r1 = std::min(L, r0 + row_chunk);
            const int64_t R = r1 - r0, N = r1;
            const int64_t Rp = (R + vr - 1) / vr * vr;
            const int64_t T = (N + Bc - 1) / Bc;
            Tensor qc = q[b].narrow(0, r0, R).view({R, Hkv, G, D}).to(torch::kFloat);
            Tensor kc = k[b].narrow(0, 0, N).to(torch::kFloat);
            Tensor S = torch::einsum("rhgd,nhd->hgrn", {qc, kc}) * scale;   // [Hkv, G, R, N]
            Tensor causal = torch::arange(N, lopts).unsqueeze(0) > torch::arange(r0, r1, lopts).unsqueeze(1);
            S = S.masked_fill(causal, kNegInf);
            Tensor Sp = F::pad(S, F::PadFuncOptions({0, T * Bc - N, 0, Rp - R}).value(kNegInf));
            Tensor m_tile = std::get<0>(Sp.view({Hkv, G, Rp, T, Bc}).max(-1)); // [Hkv, G, Rp, T]
            Tensor m_run = std::get<0>(torch::cummax(m_tile, -1));
            Tensor row_valid = m_tile > kNegInf;
            Tensor row_skip = ((m_tile - m_run) < lnl).logical_or(row_valid.logical_not());
            Tensor unit_skip = row_skip.view({Hkv, G, Rp / vr, vr, T}).all(3);
            Tensor unit_rows = unit_skip.repeat_interleave(vr, 2);           // [Hkv, G, Rp, T]
            if (stats.has_value()) {
                total += row_valid.sum();
                skipped += row_valid.logical_and(unit_rows).sum();
            }
            Tensor drop = unit_rows.narrow(2, 0, R).repeat_interleave(Bc, -1).narrow(-1, 0, N);
            S = S.masked_fill(drop, kNegInf);
            Tensor Pm = torch::softmax(S, -1).to(q.scalar_type());
            out[b].narrow(0, r0, R).copy_(
                torch::einsum("hgrn,nhd->rhgd", {Pm, v[b].narrow(0, 0, N)}).reshape({R, Hq, D}));
        }
    }
    if (stats.has_value()) stats->add_(torch::stack({skipped, total}).to(stats->dtype()));
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode", &blasst_decode, "BLASST decode over paged KV",
          py::arg("q"), py::arg("k_cache"), py::arg("v_cache"), py::arg("block_tables"),
          py::arg("seq_lens"), py::arg("scale"), py::arg("threshold_scale_factor"),
          py::arg("stats") = py::none());
    m.def("prefill", &blasst_prefill, "BLASST causal prefill",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("scale"),
          py::arg("threshold_scale_factor"), py::arg("stats") = py::none());
    m.def("config", &blasst_config, "Skip granularity of this implementation",
          py::arg("B"), py::arg("Hq"), py::arg("Hkv"), py::arg("L"));
}
