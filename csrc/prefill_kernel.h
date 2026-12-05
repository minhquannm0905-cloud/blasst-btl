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

namespace blasst_pre {

using namespace blasst_dec;

constexpr int PBC = 64;   // keys per tile
constexpr int PBR = 32;   // query rows per wave (= vote_rows)
constexpr int CH = HD / 8;  // 16-byte chunks per row (16)

template <bool STATS>
__global__ __launch_bounds__(256, 2) void prefill_kernel(
    const uint16_t* __restrict__ q,   // [B, L, Hq, HD]
    const uint16_t* __restrict__ k,   // [B, L, Hkv, HD]
    const uint16_t* __restrict__ v,   // [B, L, Hkv, HD]
    uint16_t* __restrict__ out,       // [B, L, Hq, HD]
    unsigned long long* __restrict__ stats, int L, int Hq, int Hkv, float qscale, float lnl2) {
    // K tile: row-major, 16-byte chunk c of key t stored at chunk (c ^ (t & 7)) -> no bank
    // conflicts when 16 lanes read the same chunk of 16 different keys.
    __shared__ uint4 sK[PBC * CH];
    __shared__ uint4 sV[PBC * CH];

    const int nthr = blockDim.x;
    const int wpb = nthr >> 6;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int li = lane & 15, lg = lane >> 4;
    const int G = Hq / Hkv;
    const int nrb = (L + PBR - 1) / PBR;
    const int rblk = nrb - 1 - int(blockIdx.x);  // heavy (late) row blocks first
    const int r0 = rblk * PBR;
    const int hq = blockIdx.y * wpb + wave;
    const int hk = (blockIdx.y * wpb) / G;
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
            qf[rb][2 * i] = pack4(w.x, w.y);
            qf[rb][2 * i + 1] = pack4(w.z, w.w);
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
            if (key < L) {
                const size_t off = ((size_t(b) * L + key) * Hkv + hk) * HD + ch * 8;
                kw = *reinterpret_cast<const uint4*>(k + off);
                vw = *reinterpret_cast<const uint4*>(v + off);
            }
            sK[t * CH + (ch ^ (t & 7))] = kw;
            sV[t * CH + ch] = vw;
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
                    c = mfma16(pack4(kw[i].x, kw[i].y), qf[rb][2 * i], c);
                    c = mfma16(pack4(kw[i].z, kw[i].w), qf[rb][2 * i + 1], c);
                }
                s[kb][rb] = c;
            }
        }

        // scale + causal / length mask (select), row max. Lane holds rows 16*rb + li,
        // keys key0 + 16*kb + 4*lg + r.
        float mt[2], mn[2];
        bool rs_all = true;
#pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
            const int row = r0 + 16 * rb + li;
            float m = -INFINITY;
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
            mt[rb] = m;
            mn[rb] = fmaxf(m_run[rb], m);
            const bool row_skip = (m == -INFINITY) || (m - mn[rb] < lnl2);
            rs_all = rs_all && row_skip;
        }
        const bool skip = (lnl2 > -INFINITY) && __all(rs_all);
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
#pragma unroll
            for (int kb = 0; kb < 4; ++kb)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float x = s[kb][rb][r];
                    const float p = (x == -INFINITY) ? 0.f : exp2f(x - mn[rb]);
                    ps += p;
                    pa[kb][rb][r] = short(f2bf(p));
                }
            const float alpha = (mn[rb] == -INFINITY) ? 1.f : exp2f(m_run[rb] - mn[rb]);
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
            for (int jj = 0; jj < 4; ++jj) vw[jj] = sV[(16 * kb + 4 * lg + jj) * CH + li];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                bf16x4 vb;
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) vb[jj] = bf16_at(vw[jj], n);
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
