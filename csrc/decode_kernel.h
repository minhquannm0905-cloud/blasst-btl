// BLASST decode kernels (HIP, gfx90a). Step 1: scalar FP32 version.
//
// One workgroup = (split, KV head, sequence). It handles all G = Hq/Hkv query heads
// of that KV head, so one skip vote covers the whole head group (group_heads = True).
//
// Per KV tile of BC keys:
//   1. S = Q K^T for the G heads (Q pre-scaled by scale * log2(e), so we can use exp2)
//   2. tile max per head, running max, skip vote:  m_tile - m_run < log2(lambda) for all heads
//   3. if kept: P = exp2(S - m_run), V tile -> LDS (only now: a skipped tile never loads V),
//      O = alpha * O + P V,  l = alpha * l + rowsum(P)
// With num_splits > 1, each split writes (O, m, l) and decode_combine_kernel merges them.
//
// This file contains only HIP code (no torch), so it can also be tested on its own.
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#ifndef BL_DEV
#define BL_DEV __device__ inline
#endif

namespace blasst_dec {

constexpr int NT = 256;   // threads per workgroup (4 wavefronts)
constexpr int HD = 128;   // head dim
constexpr int PAGE = 64;  // tokens per KV-cache page
constexpr float kLog2e = 1.4426950408889634f;

// ---- bf16 helpers (bit tricks, no header dependency) ------------------------
BL_DEV float bflo(uint32_t w) { return __builtin_bit_cast(float, w << 16); }
BL_DEV float bfhi(uint32_t w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
BL_DEV float bf2f(uint16_t h) { return __builtin_bit_cast(float, uint32_t(h) << 16); }
BL_DEV uint16_t f2bf(float f) {  // round to nearest even
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;  // NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// ---- QK: scores of one tile ---------------------------------------------------
// Thread layout: TPT = NT / BC threads per key, each owns DPT = HD / TPT dims.
// Lanes of one key are adjacent, so a butterfly over xor masks 1..TPT/2 sums them.
template <int G, int BC>
BL_DEV void qk_scores(const uint16_t* __restrict__ kc, const float* __restrict__ sQ, int page,
                      int off0, int Hkv, int h, int tk, int pp, bool valid, float (&s)[G]) {
    constexpr int TPT = NT / BC;
    constexpr int DPT = HD / TPT;
    const uint4* kp = reinterpret_cast<const uint4*>(
        kc + ((size_t(page) * PAGE + off0 + tk) * Hkv + h) * HD + pp * DPT);
    float kf[DPT];
#pragma unroll
    for (int i = 0; i < DPT / 8; ++i) {
        const uint4 w = kp[i];
        kf[8 * i + 0] = bflo(w.x);
        kf[8 * i + 1] = bfhi(w.x);
        kf[8 * i + 2] = bflo(w.y);
        kf[8 * i + 3] = bfhi(w.y);
        kf[8 * i + 4] = bflo(w.z);
        kf[8 * i + 5] = bfhi(w.z);
        kf[8 * i + 6] = bflo(w.w);
        kf[8 * i + 7] = bfhi(w.w);
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float4* qp = reinterpret_cast<const float4*>(sQ + g * HD + pp * DPT);
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < DPT / 4; ++i) {
            const float4 qv = qp[i];
            acc = fmaf(qv.x, kf[4 * i + 0], acc);
            acc = fmaf(qv.y, kf[4 * i + 1], acc);
            acc = fmaf(qv.z, kf[4 * i + 2], acc);
            acc = fmaf(qv.w, kf[4 * i + 3], acc);
        }
        s[g] = acc;
    }
#pragma unroll
    for (int m = 1; m < TPT; m <<= 1) {
#pragma unroll
        for (int g = 0; g < G; ++g) s[g] += __shfl_xor(s[g], m);
    }
    // Masked keys (past seq_len: garbage or NaN) become -inf by a select, never by a multiply.
#pragma unroll
    for (int g = 0; g < G; ++g) s[g] = valid ? s[g] : -INFINITY;
}

// ---- tile max per head over all BC keys (wave shuffles + LDS across waves) -----
template <int G, int BC>
BL_DEV void tile_max(const float (&s)[G], float (*sMaxBuf)[G], int lane, int wave, float (&mt)[G]) {
    constexpr int TPT = NT / BC;
    constexpr int NW = NT / 64;
    float mx[G];
#pragma unroll
    for (int g = 0; g < G; ++g) mx[g] = s[g];
#pragma unroll
    for (int m = TPT; m < 64; m <<= 1) {
#pragma unroll
        for (int g = 0; g < G; ++g) mx[g] = fmaxf(mx[g], __shfl_xor(mx[g], m));
    }
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < G; ++g) sMaxBuf[wave][g] = mx[g];
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float v = sMaxBuf[0][g];
#pragma unroll
        for (int w = 1; w < NW; ++w) v = fmaxf(v, sMaxBuf[w][g]);
        mt[g] = v;
    }
}

// ---- read DPV consecutive bf16 of row t of the V tile in LDS -------------------
template <int DPV>
BL_DEV void load_v_row(const uint4* __restrict__ sV, int t, int d0, uint32_t (&w)[DPV / 2]) {
    if constexpr (DPV % 8 == 0) {
#pragma unroll
        for (int i = 0; i < DPV / 8; ++i) {
            const uint4 x = sV[t * (HD / 8) + d0 / 8 + i];
            w[4 * i + 0] = x.x;
            w[4 * i + 1] = x.y;
            w[4 * i + 2] = x.z;
            w[4 * i + 3] = x.w;
        }
    } else if constexpr (DPV == 4) {
        const uint2 x = reinterpret_cast<const uint2*>(sV)[t * (HD / 4) + d0 / 4];
        w[0] = x.x;
        w[1] = x.y;
    } else {
        static_assert(DPV == 2, "DPV must be 2, 4 or a multiple of 8");
        w[0] = reinterpret_cast<const uint32_t*>(sV)[t * (HD / 2) + d0 / 2];
    }
}

// ---- main kernel: one (split, kv head, sequence) per workgroup -----------------
template <int G, int BC, bool STATS>
__global__ __launch_bounds__(NT) void decode_split_kernel(
    const uint16_t* __restrict__ q,          // [B, Hq, HD]
    const uint16_t* __restrict__ kc,         // [num_pages, PAGE, Hkv, HD]
    const uint16_t* __restrict__ vc,         // [num_pages, PAGE, Hkv, HD]
    const int* __restrict__ block_tables,    // [B, max_pages]
    const int* __restrict__ seq_lens,        // [B]
    uint16_t* __restrict__ out,              // [B, Hq, HD]       (num_splits == 1)
    float* __restrict__ part_o,              // [B, Hq, ns, HD]   (num_splits > 1)
    float* __restrict__ part_ml,             // [B, Hq, ns, 2]    (m, l) in log2 units
    unsigned long long* __restrict__ stats,  // [2] = (skipped, total) row-tiles
    int Hkv, int max_pages, float qscale, float a, int seed_first_tile) {
    constexpr int TPT = NT / BC;      // QK: threads per key
    constexpr int DPV = G * HD / NT;  // PV: dims per thread
    constexpr int TPH = HD / DPV;     // PV: threads per head
    constexpr int NW = NT / 64;
    static_assert(BC == 16 || BC == 32 || BC == 64, "Bc must be 16, 32 or 64");
    static_assert(DPV >= 2, "G must be >= 4");

    __shared__ float sQ[G * HD];
    __shared__ float sP[G * BC];
    __shared__ uint4 sV[BC * HD / 8];
    __shared__ float sMax[2][NW][G];

    const int split = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int ns = gridDim.x;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int Hq = Hkv * G;

    const int L = seq_lens[b];
    const int T = (L + BC - 1) / BC;      // tiles of this sequence
    const int tps = (T + ns - 1) / ns;    // tiles per split
    const int t_beg = split * tps;
    const int t_end = (t_beg + tps < T) ? t_beg + tps : T;
    // log2(lambda), lambda = a / L.  a == 0 or lambda >= 1  ->  dense (never skip).
    const float lnl2 = (a > 0.f && a < float(L)) ? log2f(a / float(L)) : -INFINITY;
    const int* bt = block_tables + size_t(b) * max_pages;

    // Q of the G heads -> LDS, pre-scaled so that S is already in log2 units.
    const uint16_t* qb = q + (size_t(b) * Hq + size_t(h) * G) * HD;
    for (int c = tid; c < G * HD; c += NT) sQ[c] = bf2f(qb[c]) * qscale;
    __syncthreads();

    const int tk = tid / TPT, pp = tid % TPT;              // QK mapping
    const int go = tid / TPH, d0 = (tid % TPH) * DPV;      // PV mapping

    float m_run[G];
#pragma unroll
    for (int g = 0; g < G; ++g) m_run[g] = -INFINITY;
    float acc[DPV];
#pragma unroll
    for (int i = 0; i < DPV; ++i) acc[i] = 0.f;
    float l_run = 0.f;
    int n_skip = 0;
    int it = 0;  // parity of the sMax buffer

    // seed_first_tile: split k > 0 starts its running max at tile 0's max (attention sinks).
    if (seed_first_tile && split > 0 && t_beg < t_end) {
        float s[G], mt[G];
        qk_scores<G, BC>(kc, sQ, bt[0], 0, Hkv, h, tk, pp, tk < L, s);
        tile_max<G, BC>(s, sMax[it & 1], lane, wave, mt);
        ++it;
#pragma unroll
        for (int g = 0; g < G; ++g) m_run[g] = mt[g];
    }

    for (int j = t_beg; j < t_end; ++j) {
        const int tok0 = j * BC;
        const int page = bt[tok0 / PAGE];
        const int off0 = tok0 % PAGE;

        float s[G], mt[G], mn[G];
        qk_scores<G, BC>(kc, sQ, page, off0, Hkv, h, tk, pp, tok0 + tk < L, s);
        tile_max<G, BC>(s, sMax[it & 1], lane, wave, mt);
        ++it;

        // Vote: skip only if every head of the group says skip. All threads compute the
        // same value from the same LDS data, so the branch below is uniform.
        bool skip = lnl2 > -INFINITY;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            mn[g] = fmaxf(m_run[g], mt[g]);
            const bool row_skip = (mt[g] == -INFINITY) || (mt[g] - mn[g] < lnl2);
            skip = skip && row_skip;
        }
        if (skip) {  // a skipped tile never raises the running max, so nothing to update
            if (STATS) ++n_skip;
            continue;
        }

        // P = exp2(S - m_new) -> LDS (one lane per head among the TPT lanes of a key).
#pragma unroll
        for (int g = 0; g < G; ++g)
            if ((g % TPT) == pp) sP[g * BC + tk] = exp2f(s[g] - mn[g]);

        // V tile -> LDS, masked keys set to 0 by a select (the cache may hold NaN there).
        const uint16_t* vbase = vc + ((size_t(page) * PAGE + off0) * Hkv + h) * HD;
        for (int c = tid; c < BC * (HD / 8); c += NT) {
            const int tv = c / (HD / 8), part = c % (HD / 8);
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (tok0 + tv < L)
                val = *reinterpret_cast<const uint4*>(vbase + size_t(tv) * Hkv * HD + part * 8);
            sV[c] = val;
        }
        __syncthreads();

        // O = alpha * O + P V for head `go`, dims [d0, d0 + DPV).
        float alpha = 0.f;
#pragma unroll
        for (int g = 0; g < G; ++g)
            if (g == go) alpha = exp2f(m_run[g] - mn[g]);
#pragma unroll
        for (int i = 0; i < DPV; ++i) acc[i] *= alpha;
        float ls = 0.f;
        const float* pr = sP + go * BC;
#pragma unroll 4
        for (int t = 0; t < BC; ++t) {
            const float pv = pr[t];
            ls += pv;
            uint32_t w[DPV / 2];
            load_v_row<DPV>(sV, t, d0, w);
#pragma unroll
            for (int i = 0; i < DPV / 2; ++i) {
                acc[2 * i + 0] = fmaf(pv, bflo(w[i]), acc[2 * i + 0]);
                acc[2 * i + 1] = fmaf(pv, bfhi(w[i]), acc[2 * i + 1]);
            }
        }
        l_run = l_run * alpha + ls;
#pragma unroll
        for (int g = 0; g < G; ++g) m_run[g] = mn[g];
        // No barrier needed here: the next tile's tile_max() barrier comes before anyone
        // rewrites sP / sV, and sMax is double-buffered.
    }

    float m_own = -INFINITY;
#pragma unroll
    for (int g = 0; g < G; ++g)
        if (g == go) m_own = m_run[g];
    const size_t row = size_t(b) * Hq + size_t(h) * G + go;
    if (ns == 1) {
        const float inv = 1.f / l_run;
#pragma unroll
        for (int i = 0; i < DPV; ++i) out[row * HD + d0 + i] = f2bf(acc[i] * inv);
    } else {
        float* po = part_o + (row * ns + split) * HD + d0;
#pragma unroll
        for (int i = 0; i < DPV; ++i) po[i] = acc[i];
        if (d0 == 0) {
            part_ml[(row * ns + split) * 2 + 0] = m_own;
            part_ml[(row * ns + split) * 2 + 1] = l_run;
        }
    }
    if (STATS && tid == 0) {
        const int n_tiles = t_end > t_beg ? t_end - t_beg : 0;
        atomicAdd(stats + 0, (unsigned long long)n_skip * G);
        atomicAdd(stats + 1, (unsigned long long)n_tiles * G);
    }
}

// ---- merge the splits: out = sum_k w_k O_k / sum_k w_k l_k, w_k = 2^(m_k - M) ----
static __global__ __launch_bounds__(HD) void decode_combine_kernel(const float* __restrict__ part_o,
                                                            const float* __restrict__ part_ml,
                                                            uint16_t* __restrict__ out, int ns) {
    const size_t row = blockIdx.x;
    const int d = threadIdx.x;
    const float* ml = part_ml + row * ns * 2;
    float M = -INFINITY;
#pragma unroll 8
    for (int k = 0; k < ns; ++k) M = fmaxf(M, ml[2 * k]);
    float lsum = 0.f, o = 0.f;
#pragma unroll 8
    for (int k = 0; k < ns; ++k) {
        const float mk = ml[2 * k];
#if defined(__HIP_CPU_RT__)
        const float w = (mk == -INFINITY) ? 0.f : exp2f(mk - M);
#else
        const float w = (mk == -INFINITY) ? 0.f : __builtin_amdgcn_exp2f(mk - M);
#endif
        lsum = fmaf(w, ml[2 * k + 1], lsum);
        o = fmaf(w, part_o[(row * ns + k) * HD + d], o);
    }
    out[row * HD + d] = f2bf(o / lsum);
}

}  // namespace blasst_dec
