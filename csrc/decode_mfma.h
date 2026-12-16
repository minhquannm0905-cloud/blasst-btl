// BLASST decode, step 2: MFMA kernel for G = Hq / Hkv in {4, 8, 16}.
//
// One WAVEFRONT = one split (a contiguous range of 16-key tiles) of one (sequence, KV head).
// A workgroup holds 4 waves = 4 consecutive splits. The waves never talk to each other:
// no LDS, no __syncthreads. Every split is merged afterwards by decode_combine_kernel.
//
// Per 16-key tile, all in registers:
//   S^T[16 keys x 16 heads] = K[16 x 128] * Q^T[128 x 16]      8 x mfma_f32_16x16x16bf16
//   vote: skip if every head has  m_tile - m_run < log2(lambda)   (one __all over the wave)
//   O[16 heads x 128] += P[16 x 16] * V[16 x 128]              8 x mfma_f32_16x16x16bf16
//
// MFMA 16x16x16 register layout (lane l, i = l % 16, g = l / 16):
//   A (16 x 16): lane holds A[i][4g .. 4g+3]
//   B (16 x 16): lane holds B[4g .. 4g+3][i]
//   C (16 x 16): lane holds C[4g .. 4g+3][i]
// Tricks used to avoid LDS entirely:
//   * The k index of a matrix product can be permuted freely (same permutation in A and B):
//     lane group g owns head dims [32g, 32g+32), so each lane reads 64 contiguous bytes of K.
//   * C of the QK product (keys 4g..4g+3 for head i) is exactly the A layout of the PV
//     product, so P goes straight from registers into the next MFMA.
//   * Output column i of PV block n is mapped to head dim 8i + n, so each lane reads
//     16 contiguous bytes of each of its 4 V rows.
#pragma once

#include "decode_kernel.h"

namespace blasst_dec {

#if defined(__HIP_CPU_RT__)
typedef short bf16x4 __attribute__((vector_size(8)));
typedef float f32x4 __attribute__((vector_size(16)));
#else
typedef short bf16x4 __attribute__((ext_vector_type(4)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
#endif

BL_DEV bf16x4 pack4(uint32_t lo, uint32_t hi) {
    bf16x4 r;
    r[0] = short(lo & 0xffffu);
    r[1] = short(lo >> 16);
    r[2] = short(hi & 0xffffu);
    r[3] = short(hi >> 16);
    return r;
}

// element n (0..7) of 8 packed bf16
BL_DEV short bf16_at(const uint4& w, int n) {
    const uint32_t x = (n < 2) ? w.x : (n < 4) ? w.y : (n < 6) ? w.z : w.w;
    return short((n & 1) ? (x >> 16) : (x & 0xffffu));
}

// D = A * B + C, 16x16x16, bf16 inputs, fp32 accumulate.
BL_DEV f32x4 mfma16(bf16x4 a, bf16x4 b, f32x4 c) {
#if defined(__HIP_CPU_RT__)
    // CPU emulation (HIP-CPU test harness only), same register layout as the hardware.
    const int l = threadIdx.x & 63;
    f32x4 d = c;
    for (int r = 0; r < 4; ++r) {
        const int row = 4 * (l >> 4) + r, col = l & 15;
        float sum = 0.f;
        for (int k = 0; k < 16; ++k) {
            const int av = __shfl(int(a[k & 3]), row + 16 * (k >> 2));
            const int bv = __shfl(int(b[k & 3]), col + 16 * (k >> 2));
            sum += bf2f(uint16_t(av)) * bf2f(uint16_t(bv));
        }
        d[r] += sum;
    }
    return d;
#else
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0);
#endif
}

// Scores of the 16-key tile starting at token tok0: s[r] = S[key tok0 + 4g + r][head i] * qscale
BL_DEV void mfma_scores(const uint16_t* __restrict__ kc, const bf16x4 (&qf)[8], int page, int off0,
                        int Hkv, int h, int li, int lg, int tok0, int L, float qscale, bool head_ok,
                        float (&s)[4]) {
    const uint4* kp = reinterpret_cast<const uint4*>(
        kc + ((size_t(page) * PAGE + off0 + li) * Hkv + h) * HD + 32 * lg);
    uint4 kw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) kw[i] = kp[i];
    f32x4 c = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        c = mfma16(pack4(kw[i].x, kw[i].y), qf[2 * i], c);
        c = mfma16(pack4(kw[i].z, kw[i].w), qf[2 * i + 1], c);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) s[r] = (head_ok && tok0 + 4 * lg + r < L) ? c[r] * qscale : -INFINITY;
}

BL_DEV float head_tile_max(const float (&s)[4]) {
    float m = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
    m = fmaxf(m, __shfl_xor(m, 16));
    m = fmaxf(m, __shfl_xor(m, 32));
    return m;
}

// G = 4, 8 or 16 query heads per KV head. The MFMA always has 16 head columns; with G < 16
// the extra columns get Q = 0 and S = -inf (they vote "skip" and contribute nothing).
template <int G, bool STATS, int TILES = 1, bool REFINE = false>
__global__ __launch_bounds__(NT) void decode_mfma_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
    const uint16_t* __restrict__ vc, const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens, float* __restrict__ part_o, float* __restrict__ part_ml,
    unsigned long long* __restrict__ stats, int Hkv, int max_pages, float qscale, float a,
    int seed_first_tile) {
    static_assert(G == 4 || G == 8 || G == 16, "G must be 4, 8 or 16");
    constexpr int BC = 16;
    const int wpb = blockDim.x >> 6;  // waves (= splits) per workgroup
    const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    const int li = lane & 15, lg = lane >> 4;
    const int h = blockIdx.y, b = blockIdx.z;
    const int ns = gridDim.x * wpb;
    const int split = blockIdx.x * wpb + wave;
    const int Hq = Hkv * G;

    const int L = seq_lens[b];
    const int T = (L + BC - 1) / BC;
    const int tps = (T + ns - 1) / ns;
    const int t_beg = split * tps;
    const int t_end = (t_beg + tps < T) ? t_beg + tps : T;
    const float lnl2 = (a > 0.f && a < float(L)) ? log2f(a / float(L)) : -INFINITY;
    const int* bt = block_tables + size_t(b) * max_pages;

    // Q as the B operand: head li, dims 32*lg + [4s, 4s+4) for k-step s. Raw bf16, the
    // scale is applied to S in fp32 afterwards.
    const bool head_ok = li < G;
    bf16x4 qf[8];
    {
        const uint4* qp = reinterpret_cast<const uint4*>(
            q + (size_t(b) * Hq + h * G + (head_ok ? li : 0)) * HD + 32 * lg);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4 w = make_uint4(0u, 0u, 0u, 0u);
            if (head_ok) w = qp[i];
            qf[2 * i] = pack4(w.x, w.y);
            qf[2 * i + 1] = pack4(w.z, w.w);
        }
    }

    float m_run = -INFINITY;  // running max of head li (log2 units)
    float l_lane = 0.f;       // partial row sum of head li over this lane's keys
    f32x4 o[8];               // O[head 4*lg + r][dim 8*li + n] = o[n][r]
#pragma unroll
    for (int n = 0; n < 8; ++n) o[n] = f32x4{0.f, 0.f, 0.f, 0.f};
    int n_skip = 0;

    if (seed_first_tile && split > 0 && t_beg < t_end) {
        float s[4];
        mfma_scores(kc, qf, bt[0], 0, Hkv, h, li, lg, 0, L, qscale, head_ok, s);
        m_run = head_tile_max(s);
    }

    // Read several independent K tiles before starting the dependent PV work.
    // Each tile retains its own skip vote and its original online-softmax order.
    for (int j = t_beg; j < t_end; j += TILES) {
        float scores[TILES][4];
        int pages[TILES];
#pragma unroll
        for (int i = 0; i < TILES; ++i) {
            if (j + i >= t_end) break;
            const int tok = (j + i) * BC;
            pages[i] = bt[tok / PAGE];
            mfma_scores(kc, qf, pages[i], tok % PAGE, Hkv, h, li, lg, tok, L,
                        qscale, head_ok, scores[i]);
        }
#pragma unroll
        for (int i = 0; i < TILES; ++i) {
            if (j + i >= t_end) break;
            const int tok0 = (j + i) * BC;
            const int page = pages[i], off0 = tok0 % PAGE;
            const auto& s = scores[i];
            const float mt = head_tile_max(s);
            const float mn = fmaxf(m_run, mt);
            const bool row_skip = (mt == -INFINITY) || (mt - mn < lnl2);
            const bool skip = (lnl2 > -INFINITY) && __all(row_skip);
            if (skip) {
                if (STATS) ++n_skip;
                continue;
            }

            // V rows (keys tok0 + 4*lg + jj), dims 8*li .. 8*li+7. Masked keys -> 0 by select.
            uint4 vw[4];
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                vw[jj] = make_uint4(0u, 0u, 0u, 0u);
                if (tok0 + 4 * lg + jj < L)
                    vw[jj] = *reinterpret_cast<const uint4*>(
                        vc + ((size_t(page) * PAGE + off0 + 4 * lg + jj) * Hkv + h) * HD + 8 * li);
            }

            // P for head li, keys 4*lg + r (already the A layout of the PV product)
            float ps = 0.f;
            bf16x4 pa, residual;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float p = (s[r] == -INFINITY) ? 0.f : exp2f(s[r] - mn);
                ps += p;
                pa[r] = short(f2bf(p));
                if constexpr (REFINE) residual[r] = short(f2bf(p - bf2f(uint16_t(pa[r]))));
            }
            const float alpha = (mn == -INFINITY) ? 1.f : exp2f(m_run - mn);
            l_lane = l_lane * alpha + ps;
            m_run = mn;

            // rescale O rows (heads 4*lg + r) by their alpha, then O += P V
            float al[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) al[r] = __shfl(alpha, 4 * lg + r);
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int r = 0; r < 4; ++r) o[n][r] *= al[r];
                bf16x4 vb;
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) vb[jj] = bf16_at(vw[jj], n);
                o[n] = mfma16(pa, vb, o[n]);
                if constexpr (REFINE) o[n] = mfma16(residual, vb, o[n]);
            }
        }
    }

    // row sums of head li over the whole wave
    float lsum = l_lane;
    lsum += __shfl_xor(lsum, 16);
    lsum += __shfl_xor(lsum, 32);

    const size_t row0 = size_t(b) * Hq + size_t(h) * G;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (4 * lg + r >= G) continue;
        float* po = part_o + ((row0 + 4 * lg + r) * ns + split) * HD + 8 * li;
#pragma unroll
        for (int n = 0; n < 8; ++n) po[n] = o[n][r];
    }
    if (lg == 0 && head_ok) {
        part_ml[((row0 + li) * ns + split) * 2 + 0] = m_run;
        part_ml[((row0 + li) * ns + split) * 2 + 1] = lsum;
    }
    if (STATS && lane == 0) {
        const int n_tiles = t_end > t_beg ? t_end - t_beg : 0;
        atomicAdd(stats + 0, (unsigned long long)n_skip * G);
        atomicAdd(stats + 1, (unsigned long long)n_tiles * G);
    }
}

}  // namespace blasst_dec
