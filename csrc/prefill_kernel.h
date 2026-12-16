// BLASST causal prefill, MFMA kernel (gfx90a), FlashAttention-2 style.
//
// Workgroup = 4 wavefronts = 4 query heads of the SAME KV head, same 32 query rows.
// The 4 waves share every K/V tile through LDS (one load, used 4 times) and have exactly
// the same causal range, so the work is balanced.
// Wave = 32 query rows of one head = one skip-decision unit (vote_rows = 32): the vote is
// a single __all over the wave, no barrier, no LDS.
//
// Per 64-key tile, per wave (16x16x16 bf16 MFMA, same register tricks as decode_mfma.h):
//   S^T[64 keys x 32 rows] = K Q^T                    4 key blocks x 2 row blocks x 8 MFMA
//   causal mask (select), row max, vote
//   O[32 rows x 128] += P V                           4 key blocks x 2 row blocks x 8 MFMA
// Tiles entirely above the diagonal are never visited.
#pragma once

#include "decode_mfma.h"  // bf16x4 / f32x4 / mfma16 / pack4 / bf16_at / bf16 helpers

// Build-time variant (prefill_variant.h is rewritten by bench_prefill.sh):
//   0 = baseline (first MFMA version)
//   1 = cheaper ALU: hardware exp2, scale fused into the exp argument, no mask work on
//       tiles that are entirely below the diagonal
//   2 = variant 1 + 8 query heads per workgroup when G % 8 == 0 (K/V reused 8x)
//   3 = variant 1 + fewer VALU ops around the MFMAs: K fragments by bit_cast, V fragments
//       by v_perm_b32 (2 ops instead of ~8), P rounded to bf16 with 2 ops
//   4 = variant 3 + 8 query heads per workgroup when G % 8 == 0
#if __has_include("prefill_variant.h")
#include "prefill_variant.h"
#endif
#ifndef PREFILL_VARIANT
#define PREFILL_VARIANT 1
#endif

namespace blasst_pre {

using namespace blasst_dec;

struct u32x2 {
    uint32_t lo, hi;
};

// two packed-bf16 words -> MFMA operand, no instructions
BL_DEV bf16x4 frag(uint32_t lo, uint32_t hi) {
#if PREFILL_VARIANT >= 3
    return __builtin_bit_cast(bf16x4, u32x2{lo, hi});
#else
    return pack4(lo, hi);
#endif
}

// (lo16(a) | lo16(b) << 16) or (hi16(a) | hi16(b) << 16)
BL_DEV uint32_t pick16(uint32_t a, uint32_t b, bool hi) {
#if defined(__HIP_CPU_RT__)
    return hi ? ((a >> 16) | (b & 0xffff0000u)) : ((a & 0xffffu) | (b << 16));
#else
    return __builtin_amdgcn_perm(b, a, hi ? 0x07060302u : 0x05040100u);
#endif
}

// element n (0..7) of each of 4 rows of 8 packed bf16 -> MFMA B operand
BL_DEV bf16x4 vfrag(const uint4 (&w)[4], int n) {
#if PREFILL_VARIANT >= 3
    const int c = n >> 1;
    const bool hi = n & 1;
    const uint32_t w0 = c == 0 ? w[0].x : c == 1 ? w[0].y : c == 2 ? w[0].z : w[0].w;
    const uint32_t w1 = c == 0 ? w[1].x : c == 1 ? w[1].y : c == 2 ? w[1].z : w[1].w;
    const uint32_t w2 = c == 0 ? w[2].x : c == 1 ? w[2].y : c == 2 ? w[2].z : w[2].w;
    const uint32_t w3 = c == 0 ? w[3].x : c == 1 ? w[3].y : c == 2 ? w[3].z : w[3].w;
    return __builtin_bit_cast(bf16x4, u32x2{pick16(w0, w1, hi), pick16(w2, w3, hi)});
#else
    bf16x4 vb;
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) vb[jj] = bf16_at(w[jj], n);
    return vb;
#endif
}

// P in [0, 1] (never NaN) -> bf16, round half up: 2 ops instead of the generic 5
BL_DEV short p2bf(float p) {
#if PREFILL_VARIANT >= 3
    return short((__builtin_bit_cast(uint32_t, p) + 0x8000u) >> 16);
#else
    return short(f2bf(p));
#endif
}

BL_DEV float fast_exp2(float x) {
#if defined(__HIP_CPU_RT__)
    return exp2f(x);
#else
    return __builtin_amdgcn_exp2f(x);  // v_exp_f32; exp2(-inf) = 0
#endif
}


using namespace blasst_dec;

constexpr int PBC = 64;   // keys per tile
constexpr int PBR = 32;   // query rows per wave (= vote_rows)
constexpr int CH = HD / 8;  // 16-byte chunks per row (16)

template <int WPB, bool STATS, bool DENSE_ALIGNED, bool DIRECT_V>
__global__ __launch_bounds__(64 * WPB, (WPB <= 4) ? 2 : 1) void prefill_kernel(
    const uint16_t* __restrict__ q,   // [B, L, Hq, HD]
    const uint16_t* __restrict__ k,   // [B, L, Hkv, HD]
    const uint16_t* __restrict__ v,   // [B, L, Hkv, HD]
    uint16_t* __restrict__ out,       // [B, L, Hq, HD]
    unsigned long long* __restrict__ stats, int L, int Hq, int Hkv, float qscale, float lnl2,
    int rows_major) {
    // K tile: row-major, 16-byte chunk c of key t stored at chunk (c ^ (t & 7)) -> no bank
    // conflicts when 16 lanes read the same chunk of 16 different keys.
    __shared__ uint4 sK[PBC * CH];
    __shared__ uint4 sV[DIRECT_V ? 1 : PBC * CH];

    constexpr int nthr = 64 * WPB;
    constexpr int wpb = WPB;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int li = lane & 15, lg = lane >> 4;
    const int G = Hq / Hkv;
    const int nrb = (L + PBR - 1) / PBR;
    // Default grid layouts (both dispatch heavy = late row blocks first):
    //   rows_major = 1: grid (head groups, row blocks, B). All head groups of the heaviest
    //                   row block go first -> best load balance (used for dense runs).
    //   rows_major = 0: grid (row blocks, head groups, B). Neighbouring workgroups share the
    //                   same KV head -> better L2 reuse (used when tiles are skipped).
    // For direct V, visit a strip of 64 row blocks per head group.
    const int hgrp = DIRECT_V ? int(blockIdx.x) / 64
                              : (rows_major ? int(blockIdx.x) : int(blockIdx.y));
    const int rank = DIRECT_V ? int(blockIdx.y) * 64 + int(blockIdx.x) % 64
                              : (rows_major ? int(blockIdx.y) : int(blockIdx.x));
    const int rblk = nrb - 1 - rank;
    const int r0 = rblk * PBR;
    const int hq = hgrp * wpb + wave;
    const int hk = (hgrp * wpb) / G;
    const int b = blockIdx.z;

    // ---- Q as the B operand: row 16*rb + li, dims 32*lg + [4s, 4s+4) --------------
    bf16x4 qf[2][8];
#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
        const int row = r0 + 16 * rb + li;
        const uint4* qp = reinterpret_cast<const uint4*>(
            q + ((size_t(b) * L + row) * Hq + hq) * HD + 32 * lg);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4 w = make_uint4(0u, 0u, 0u, 0u);
            if (row < L) w = qp[i];
            qf[rb][2 * i] = frag(w.x, w.y);
            qf[rb][2 * i + 1] = frag(w.z, w.w);
        }
    }

    float m_run[2] = {-INFINITY, -INFINITY};  // running max of row 16*rb + li
    float l_lane[2] = {0.f, 0.f};             // partial row sums (this lane's keys)
    f32x4 o[2][8];                            // O[row 16*rb + 4*lg + r][dim 8*li + n]
#pragma unroll
    for (int rb = 0; rb < 2; ++rb)
#pragma unroll
        for (int n = 0; n < 8; ++n) o[rb][n] = f32x4{0.f, 0.f, 0.f, 0.f};
    unsigned c_tot = 0, c_skip = 0;

    const int T = (L + PBC - 1) / PBC;
    const int last_row = (r0 + PBR - 1 < L - 1) ? r0 + PBR - 1 : L - 1;
    const int j_end = (last_row / PBC + 1 < T) ? last_row / PBC + 1 : T;  // causal limit

    for (int j = 0; j < j_end; ++j) {
        const int key0 = j * PBC;
        // ---- K, V tile -> LDS (keys past L are zero) --------------------------------
        __syncthreads();  // everyone is done with the previous tile
        for (int c = tid; c < PBC * CH; c += nthr) {
            const int t = c / CH, ch = c % CH;
            const int key = key0 + t;
            uint4 kw = make_uint4(0u, 0u, 0u, 0u), vw = kw;
            if (DENSE_ALIGNED || key < L) {
                const size_t off = ((size_t(b) * L + key) * Hkv + hk) * HD + ch * 8;
                kw = *reinterpret_cast<const uint4*>(k + off);
                if constexpr (!DIRECT_V) vw = *reinterpret_cast<const uint4*>(v + off);
            }
            sK[t * CH + (ch ^ (t & 7))] = kw;
            if constexpr (!DIRECT_V) sV[t * CH + ch] = vw;
        }
        __syncthreads();

        // ---- S^T = K Q^T -------------------------------------------------------------
        f32x4 s[4][2];
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int t = 16 * kb + li;
            uint4 kw[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) kw[i] = sK[t * CH + ((4 * lg + i) ^ (t & 7))];
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                f32x4 c = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    c = mfma16(frag(kw[i].x, kw[i].y), qf[rb][2 * i], c);
                    c = mfma16(frag(kw[i].z, kw[i].w), qf[rb][2 * i + 1], c);
                }
                s[kb][rb] = c;
            }
        }

        // causal / length mask (select), row max. Lane holds rows 16*rb + li,
        // keys key0 + 16*kb + 4*lg + r. Variant >= 1 keeps S unscaled (the scale is folded
        // into the max and the exp argument) and skips the mask on interior tiles.
        float mt[2], mn[2];
        bool rs_all = true;
#if PREFILL_VARIANT >= 1
        const bool interior = (key0 + PBC - 1 <= r0) && (DENSE_ALIGNED || r0 + PBR <= L);
#endif
#pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
            const int row = r0 + 16 * rb + li;
            float m = -INFINITY;
#if PREFILL_VARIANT >= 1
            if (interior) {
#pragma unroll
                for (int kb = 0; kb < 4; ++kb)
#pragma unroll
                    for (int r = 0; r < 4; ++r) m = fmaxf(m, s[kb][rb][r]);
            } else {
#pragma unroll
                for (int kb = 0; kb < 4; ++kb)
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int key = key0 + 16 * kb + 4 * lg + r;
                        const bool valid = key <= row && row < L && key < L;
                        const float x = valid ? s[kb][rb][r] : -INFINITY;
                        s[kb][rb][r] = x;
                        m = fmaxf(m, x);
                    }
            }
            m = fmaxf(m, __shfl_xor(m, 16));
            m = fmaxf(m, __shfl_xor(m, 32));
            m *= qscale;  // max(S) * scale == max(S * scale): scaling by > 0 is monotonic
#else
#pragma unroll
            for (int kb = 0; kb < 4; ++kb)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int key = key0 + 16 * kb + 4 * lg + r;
                    const bool valid = key <= row && row < L && key < L;
                    const float x = valid ? s[kb][rb][r] * qscale : -INFINITY;
                    s[kb][rb][r] = x;
                    m = fmaxf(m, x);
                }
            m = fmaxf(m, __shfl_xor(m, 16));
            m = fmaxf(m, __shfl_xor(m, 32));
#endif
            mt[rb] = m;
            mn[rb] = fmaxf(m_run[rb], m);
            const bool row_skip = (m == -INFINITY) || (m - mn[rb] < lnl2);
            rs_all = rs_all && row_skip;
        }
        const bool skip = !DENSE_ALIGNED && (lnl2 > -INFINITY) && __all(rs_all);
        if (STATS && lg == 0) {
#pragma unroll
            for (int rb = 0; rb < 2; ++rb)
                if (mt[rb] != -INFINITY) {
                    ++c_tot;
                    if (skip) ++c_skip;
                }
        }
        if (skip) continue;  // skipped unit: running max unchanged, no exp, no PV

        // ---- P = exp2(S - m_new) (A layout of PV), alpha, rescale O --------------------
        bf16x4 pa[4][2];
#pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
            float ps = 0.f;
            const float mfin = (mn[rb] == -INFINITY) ? 0.f : mn[rb];  // rows without keys: P = 0
            (void)mfin;
#pragma unroll
            for (int kb = 0; kb < 4; ++kb)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float x = s[kb][rb][r];
#if PREFILL_VARIANT >= 1
                    const float p = fast_exp2(fmaf(x, qscale, -mfin));  // x = -inf -> 0
#else
                    const float p = (x == -INFINITY) ? 0.f : exp2f(x - mn[rb]);
#endif
                    ps += p;
                    pa[kb][rb][r] = p2bf(p);
                }
#if PREFILL_VARIANT >= 1
            const float alpha = (mn[rb] == -INFINITY) ? 1.f : fast_exp2(m_run[rb] - mn[rb]);
#else
            const float alpha = (mn[rb] == -INFINITY) ? 1.f : exp2f(m_run[rb] - mn[rb]);
#endif
            l_lane[rb] = l_lane[rb] * alpha + ps;
            m_run[rb] = mn[rb];
            float al[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) al[r] = __shfl(alpha, 4 * lg + r);
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int r = 0; r < 4; ++r) o[rb][n][r] *= al[r];
        }

        // ---- O += P V ------------------------------------------------------------------
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            uint4 vw[4];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const int t = 16 * kb + 4 * lg + jj;
                if constexpr (DIRECT_V) {
                    // Full tiles only. Skipped waves never fetch these values.
                    const size_t off = ((size_t(b) * L + key0 + t) * Hkv + hk) * HD;
                    vw[jj] = reinterpret_cast<const uint4*>(v + off)[li];
                } else {
                    vw[jj] = sV[t * CH + li];
                }
            }
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const bf16x4 vb = vfrag(vw, n);
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) o[rb][n] = mfma16(pa[kb][rb], vb, o[rb][n]);
            }
        }
    }

    // ---- normalize and store ---------------------------------------------------------------
#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
        float lsum = l_lane[rb];
        lsum += __shfl_xor(lsum, 16);
        lsum += __shfl_xor(lsum, 32);  // row 16*rb + li
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float lr = __shfl(lsum, 4 * lg + r);  // row 16*rb + 4*lg + r
            const int row = r0 + 16 * rb + 4 * lg + r;
            const float inv = lr > 0.f ? 1.f / lr : 0.f;
            uint32_t w[4];
#pragma unroll
            for (int n2 = 0; n2 < 4; ++n2)
                w[n2] = uint32_t(f2bf(o[rb][2 * n2][r] * inv)) |
                        (uint32_t(f2bf(o[rb][2 * n2 + 1][r] * inv)) << 16);
            if (row < L)
                *reinterpret_cast<uint4*>(out + ((size_t(b) * L + row) * Hq + hq) * HD + 8 * li) =
                    make_uint4(w[0], w[1], w[2], w[3]);
        }
    }
    if (STATS) {
        unsigned t = c_tot, sk = c_skip;
#pragma unroll
        for (int m = 1; m < 64; m <<= 1) {
            t += unsigned(__shfl_xor(int(t), m));
            sk += unsigned(__shfl_xor(int(sk), m));
        }
        if (lane == 0) {
            atomicAdd(stats + 0, (unsigned long long)sk);
            atomicAdd(stats + 1, (unsigned long long)t);
        }
    }
}

}  // namespace blasst_pre
