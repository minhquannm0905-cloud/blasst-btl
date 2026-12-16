#pragma once
#include "prefill_kernel.h"

namespace blasst_pre {
using f32x16 = float __attribute__((ext_vector_type(16)));
BL_DEV f32x16 mfma32(bf16x4 a, bf16x4 b, f32x16 c) {
    return __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(a,b,c,0,0,0);
}

// Full tiles only. Each wave covers all 32 query rows.
template <int WPB, bool STATS, bool DENSE_ALIGNED>
__global__ __launch_bounds__(64 * WPB, (WPB <= 4) ? 2 : 1) void prefill32(
    const uint16_t* __restrict__ q,   // [B, L, Hq, HD]
    const uint16_t* __restrict__ k,   // [B, L, Hkv, HD]
    const uint16_t* __restrict__ v,   // [B, L, Hkv, HD]
    uint16_t* __restrict__ out,       // [B, L, Hq, HD]
    unsigned long long* __restrict__ stats, int L, int Hq, int Hkv, float qscale, float lnl2,
    int rows_major) {
    static_assert(PBR == 32 && PBC == 64 && HD == 128);
    // Swizzle K in 16-byte chunks. V is read back in 8-byte chunks.
    __shared__ uint4 sK[PBC * CH];
    __shared__ uint4 sV[PBC * CH];

    constexpr int nthr = 64 * WPB;
    constexpr int wpb = WPB;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int li = lane & 31, lg = lane >> 5;
    const int G = Hq / Hkv;
    const int nrb = (L + PBR - 1) / PBR;
    const int hgrp = rows_major ? int(blockIdx.x) : int(blockIdx.y);
    const int rank = rows_major ? int(blockIdx.y) : int(blockIdx.x);
    const int rblk = nrb - 1 - rank;
    const int r0 = rblk * PBR;
    const int hq = hgrp * wpb + wave;
    const int hk = (hgrp * wpb) / G;
    const int b = blockIdx.z;

    // QK: each lane owns one query row and half the reduction dimension.
    // Use the same permutation of the 128 channels in Q and K.
    const int row = r0 + li;
    bf16x4 qf[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const size_t off = ((size_t(b) * L + row) * Hq + hq) * HD;
        const uint4 w = reinterpret_cast<const uint4*>(q + off)[8 * lg + i];
        qf[2*i] = frag(w.x,w.y);
        qf[2*i+1] = frag(w.z,w.w);
    }
    float m_run = -INFINITY, l_lane = 0.f;
    f32x16 o[4] = {};
    unsigned total = 0, skipped = 0;
    const int j_end = r0 / PBC + 1;
    for (int j = 0; j < j_end; ++j) {
        const int key0 = j * PBC;
        __syncthreads();
#pragma unroll
        for (int c = tid; c < PBC * CH; c += nthr) {
            const int t = c / CH, ch = c % CH;
            const size_t off = ((size_t(b) * L + key0 + t) * Hkv + hk) * HD + ch * 8;
            sK[t * CH + (ch ^ (t & 7))] = *reinterpret_cast<const uint4*>(k + off);
            sV[c] = *reinterpret_cast<const uint4*>(v + off);
        }
        __syncthreads();

        f32x16 s[2] = {};
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            const int t = 32 * kb + li;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 w = sK[t * CH + ((8 * lg + i) ^ (t & 7))];
                s[kb] = mfma32(frag(w.x,w.y), qf[2*i], s[kb]);
                s[kb] = mfma32(frag(w.z,w.w), qf[2*i+1], s[kb]);
            }
        }
        // Accumulator group g covers keys 8*g + 4*lg + [0,4).
        if (j == j_end-1) {
#pragma unroll
            for (int kb = 0; kb < 2; ++kb)
#pragma unroll
                for (int r = 0; r < 16; ++r)
                    if (key0 + 32*kb + 8*(r/4) + 4*lg + r%4 > row)
                        s[kb][r] = -INFINITY;
        }
        float m = -INFINITY;
#pragma unroll
        for (int r = 0; r < 16; ++r)
            m = fmaxf(m, fmaxf(s[0][r],s[1][r]));
        m = fmaxf(m,__shfl_xor(m,32)) * qscale;
        const float mn = fmaxf(m,m_run);
        const bool skip = !DENSE_ALIGNED && __all(m - mn < lnl2);
        if (STATS && lane == 0) {
            total += PBR;
            if (skip) skipped += PBR;
        }
        if (skip) continue;
        bf16x4 pa[8];
        float ps = 0.f;
#pragma unroll
        for (int g = 0; g < 8; ++g)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float p = fast_exp2(fmaf(s[g/4][4*(g%4)+r],qscale,-mn));
                ps += p;
                pa[g][r] = p2bf(p);
            }
        const float alpha = fast_exp2(m_run-mn);
        m_run = mn;
        l_lane = l_lane*alpha + ps;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const float al = __shfl(alpha,8*(r/4)+4*lg+r%4);
#pragma unroll
            for (int n = 0; n < 4; ++n) o[n][r] *= al;
        }
        // PV: lane li owns columns 4*li + [0,4).
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint2 w[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int t = 8*g + 4*lg + r;
                w[r] = reinterpret_cast<const uint2*>(sV)[32*t+li];
            }
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t a = n < 2 ? w[0].x : w[0].y;
                const uint32_t b0 = n < 2 ? w[1].x : w[1].y;
                const uint32_t c = n < 2 ? w[2].x : w[2].y;
                const uint32_t d = n < 2 ? w[3].x : w[3].y;
                o[n] = mfma32(pa[g],frag(pick16(a,b0,n&1),pick16(c,d,n&1)),o[n]);
            }
        }
    }

    float inv = 1.f / (l_lane + __shfl_xor(l_lane,32));
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int rr = 8*(r/4)+4*lg+r%4;
        const float scale = __shfl(inv,rr);
        const size_t off = ((size_t(b) * L + r0 + rr) * Hq + hq) * HD;
        reinterpret_cast<uint2*>(out + off)[li] = make_uint2(
            uint32_t(f2bf(o[0][r]*scale)) | (uint32_t(f2bf(o[1][r]*scale)) << 16),
            uint32_t(f2bf(o[2][r]*scale)) | (uint32_t(f2bf(o[3][r]*scale)) << 16));
    }
    if (STATS && lane == 0) {
        atomicAdd(stats, (unsigned long long)skipped);
        atomicAdd(stats+1, (unsigned long long)total);
    }
}

} // namespace blasst_pre
