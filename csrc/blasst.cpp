// Final Project: Sparse Attention with BLASST
// Decode: decode.cpp, decode_kernel.h, decode_mfma.h. Prefill: prefill.cpp, prefill_kernel.h.
// All math runs in HIP kernels; torch is only used for torch::empty / empty_like.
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

using torch::Tensor;

// ---- decode.cpp -------------------------------------------------------------
int64_t decode_cfg_bc(int64_t Hq, int64_t Hkv);
bool decode_cfg_seed_first_tile();
int64_t decode_cfg_num_splits(int64_t B, int64_t Hq, int64_t Hkv, int64_t L);
Tensor decode_hip(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache,
                  const Tensor& block_tables, const Tensor& seq_lens, double scale,
                  double threshold_scale_factor, c10::optional<Tensor> stats);

// ---- prefill.cpp ------------------------------------------------------------
int64_t prefill_cfg_br();
int64_t prefill_cfg_bc();
int64_t prefill_cfg_vote_rows();
Tensor prefill_hip(const Tensor& q, const Tensor& k, const Tensor& v, double scale,
                   double threshold_scale_factor, c10::optional<Tensor> stats);

static constexpr bool kDecodeGroupHeads = true;

// ---------------------------------------------------------------------------
// Configuration: what granularity the kernels skip at (single source of truth:
// decode.cpp and prefill.cpp).
// ---------------------------------------------------------------------------
py::dict blasst_config(int64_t B, int64_t Hq, int64_t Hkv, int64_t L) {
    py::dict dec, pre, cfg;
    dec["Bc"] = decode_cfg_bc(Hq, Hkv);
    dec["group_heads"] = kDecodeGroupHeads;
    dec["num_splits"] = decode_cfg_num_splits(B, Hq, Hkv, L);
    dec["seed_first_tile"] = decode_cfg_seed_first_tile();
    pre["Br"] = prefill_cfg_br();
    pre["Bc"] = prefill_cfg_bc();
    pre["vote_rows"] = prefill_cfg_vote_rows();
    cfg["decode"] = dec;
    cfg["prefill"] = pre;
    return cfg;
}

// Decode: q [B, Hq, D], paged KV cache [num_pages, 64, Hkv, D]
Tensor blasst_decode(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache,
                     const Tensor& block_tables, const Tensor& seq_lens, double scale,
                     double threshold_scale_factor, c10::optional<Tensor> stats) {
    return decode_hip(q, k_cache, v_cache, block_tables, seq_lens, scale, threshold_scale_factor,
                      stats);
}

// Prefill (causal, contiguous): q [B, L, Hq, D], k/v [B, L, Hkv, D]
Tensor blasst_prefill(const Tensor& q, const Tensor& k, const Tensor& v, double scale,
                      double threshold_scale_factor, c10::optional<Tensor> stats) {
    return prefill_hip(q, k, v, scale, threshold_scale_factor, stats);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode", &blasst_decode, "BLASST decode",
          py::arg("q"), py::arg("k_cache"), py::arg("v_cache"), py::arg("block_tables"),
          py::arg("seq_lens"), py::arg("scale"), py::arg("threshold_scale_factor"),
          py::arg("stats") = py::none());
    m.def("prefill", &blasst_prefill, "BLASST prefill",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("scale"),
          py::arg("threshold_scale_factor"), py::arg("stats") = py::none());
    m.def("config", &blasst_config, "BLASST config",
          py::arg("B"), py::arg("Hq"), py::arg("Hkv"), py::arg("L"));
}
