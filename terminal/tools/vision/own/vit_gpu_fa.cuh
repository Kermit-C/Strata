// tools/vision/own/vit_gpu_fa.cuh - CUDA Tensor Core FlashAttention kernel (sm_75+, optimized for sm_89 / sm_120).
//
// Header-only, reusable across vision towers (Qwen ViT HD=72 with ld=D, Inkling-2-Mini HD=64 with ld=3*D, etc.).
// Guarded by !defined(STRATA_VIT_HIP).  On sm_80+ uses mma.sync.aligned.m16n8k16 + cp.async (overlapping sV loads with
// QK^T + online softmax); on sm_75 falls back to two mma.sync.aligned.m16n8k8 ops and synchronous uint4 loads.
//
// Design summary (Br = 128 queries/block = 8 warps x 16 queries, Bc = 64 keys/tile, DP = NT * 16 padded head dim):
//   - Q tile [16 x DP] per warp stays resident in registers for the entire key loop.
//   - K and V tiles [64 x DP] live in shared memory padded by +8 halfs per row (mathematically bank-conflict-free
//     for ldmatrix.m8n8.x2 across every NT = 1..6; total smem ~22.5 KB at HD=72 -> 2-4 blocks/SM on sm_89/sm_120,
//     halving K/V HBM traffic via Br=128).
//   - Online softmax runs 100% in registers using 4-lane quad shuffles and exp2f (with log2(e) folded into the scale):
//     the C-fragment of two adjacent m16n8k16 S tiles maps 1-to-1 to one m16n8k16 A-fragment of P with ZERO shuffles
//     and ZERO shared memory for P!
//   - Template parameter F16_ACC:
//       false: FP32 accumulation in MMA (.f32.f16.f16.f32) everywhere.
//       true:  FP16 per-tile accumulation in MMA (.f16.f16.f16.f16 -> 2x Tensor Core throughput on consumer GeForce
//              sm_89 RTX 4090 & sm_120 RTX 5090!) with exact FP32 online softmax and FP32 cross-tile O accumulation.
//   - Handles arbitrary N (including non-multiples of 8), arbitrary H, HD <= 96 (HD % 8 == 0), and arbitrary 8-aligned
//     leading dimensions ld_q, ld_k, ld_v, ld_o.
#pragma once

#if !defined(STRATA_VIT_HIP)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata_vit {

namespace fa_cuda_detail {

constexpr int kFaBr = 128;      // max CTA query tile (multiple of both 64 and 128 for chunk alignment)
constexpr int kFaBc = 64;       // keys per tile
// F16_ACC uses fewer registers per thread -> Br=128 (8 warps) halves K/V HBM traffic without spilling;
// FP32-accum needs more registers -> Br=64 (4 warps) keeps higher occupancy and avoids register spills.
template <bool F16_ACC> constexpr int kFaBrFor = F16_ACC ? 128 : 64;
template <bool F16_ACC> constexpr int kFaThreadsFor = F16_ACC ? 256 : 128;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t pack_half2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

__device__ __forceinline__ float2 unpack_half2(uint32_t u) {
    __half2 h;
    memcpy(&h, &u, 4);
    return __half22float2(h);
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    const uint32_t addr = smem_u32(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    const uint32_t addr = smem_u32(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%7, %8}, {%9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "r"(a2), "r"(a3), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    uint32_t& d01, uint32_t& d23,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d01), "+r"(d23)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3}, {%4}, {%0, %1};\n"
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%5, %6}, {%7}, {%0, %1};\n"
        : "+r"(d01), "+r"(d23)
        : "r"(a0), "r"(a1), "r"(b0), "r"(a2), "r"(a3), "r"(b1));
#endif
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t addr = smem_u32(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}
#endif

#endif  // __CUDA_ARCH__ >= 750

}  // namespace fa_cuda_detail

// Fused multi-head self-attention: out[qi, h, :] = softmax(extra_scale * Q[qi, h, :] @ K[:, h, :]^T) @ V[:, h, :]
// for qi in [q0, q0 + qc) and h in [0, H).  Q/K/V are FP16 (uint16_t), out is FP32.
// Requirements: hd <= 96, hd % 8 == 0, NT == (hd + 15) / 16, ld_{q,k,v,o} % 8 == 0, base pointers 16-byte aligned.
template <int NT, bool F16_ACC>
__global__ void __launch_bounds__(F16_ACC ? 256 : 128) k_attn_fa_cuda(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    float* __restrict__ out,
    int N, int q0, int qc, int H, int hd,
    int ld_q, int ld_k, int ld_v, int ld_o,
    float extra_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace fa_cuda_detail;
    (void) H;
    constexpr int kFaBr = kFaBrFor<F16_ACC>;
    constexpr int kFaThreads = kFaThreadsFor<F16_ACC>;
    constexpr int DP = NT * 16;
    constexpr int STRIDE = DP + 8;   // +8 halfs = +16B: 16-byte aligned and 0 bank conflicts for ldmatrix.x2
    constexpr int CH = DP / 8;       // 128-bit chunks per row
    constexpr float kLog2e = 1.4426950408889634f;
    const float log2e_scale = kLog2e * extra_scale;

    alignas(16) __shared__ uint16_t sK[kFaBc][STRIDE];
    alignas(16) __shared__ uint16_t sV[kFaBc][STRIDE];

    const int h = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;          // 0..7
    const int tid_in_group = lane & 3;       // 0..3
    const int qw = q0 + blockIdx.x * kFaBr + warp * 16;
    const int q_end = q0 + qc;
    const size_t hoff = (size_t) h * (size_t) hd;

    // Load this warp's 16 x DP Q tile into m16n8k16 A-fragments once.
    uint32_t qa[NT][4];
    {
        const int qi0 = qw + group_id;
        const int qi1 = qw + group_id + 8;
        const bool ok0 = qi0 < q_end;
        const bool ok1 = qi1 < q_end;
        const uint16_t* qr0 = ok0 ? (q + (size_t) qi0 * (size_t) ld_q + hoff) : nullptr;
        const uint16_t* qr1 = ok1 ? (q + (size_t) qi1 * (size_t) ld_q + hoff) : nullptr;
#pragma unroll
        for (int s = 0; s < NT; ++s) {
            const int c0 = s * 16 + 2 * tid_in_group;
            const int c1 = c0 + 8;
            qa[s][0] = (ok0 && c0 < hd) ? *reinterpret_cast<const uint32_t*>(qr0 + c0) : 0u;
            qa[s][1] = (ok1 && c0 < hd) ? *reinterpret_cast<const uint32_t*>(qr1 + c0) : 0u;
            qa[s][2] = (ok0 && c1 < hd) ? *reinterpret_cast<const uint32_t*>(qr0 + c1) : 0u;
            qa[s][3] = (ok1 && c1 < hd) ? *reinterpret_cast<const uint32_t*>(qr1 + c1) : 0u;
        }
    }

    // Output accumulator in FP32 across all key tiles: NT*2 N-tiles of 16x8.
    float o[NT * 2][4];
#pragma unroll
    for (int nt = 0; nt < NT * 2; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }
    float m_row0 = -INFINITY, m_row1 = -INFINITY;
    float l_row0 = 0.0f, l_row1 = 0.0f;

    for (int k0 = 0; k0 < N; k0 += kFaBc) {
        if (k0 > 0) __syncthreads();  // ensure all warps finished reading previous tile's sV

        // Cooperative 128-bit load of K tile [kFaBc x DP] and V tile [kFaBc x DP] across 256 threads.
        // On sm_80+, commit sK and sV in separate cp.async groups so sV loads overlap with QK^T + softmax.
#if __CUDA_ARCH__ >= 800
#pragma unroll
        for (int i = threadIdx.x; i < kFaBc * CH; i += kFaThreads) {
            const int key = i / CH;
            const int d = (i % CH) * 8;
            const int kk = k0 + key;
            if (kk < N && d < hd) {
                cp_async_cg_16(&sK[key][d], k + (size_t) kk * (size_t) ld_k + hoff + d);
            } else {
                *reinterpret_cast<uint4*>(&sK[key][d]) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
#pragma unroll
        for (int i = threadIdx.x; i < kFaBc * CH; i += kFaThreads) {
            const int key = i / CH;
            const int d = (i % CH) * 8;
            const int kk = k0 + key;
            if (kk < N && d < hd) {
                cp_async_cg_16(&sV[key][d], v + (size_t) kk * (size_t) ld_v + hoff + d);
            } else {
                *reinterpret_cast<uint4*>(&sV[key][d]) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
        cp_async_wait<1>();   // sK ready; sV still in flight
        __syncthreads();
#else
#pragma unroll
        for (int i = threadIdx.x; i < kFaBc * CH; i += kFaThreads) {
            const int key = i / CH;
            const int d = (i % CH) * 8;
            const int kk = k0 + key;
            uint4 kx = make_uint4(0, 0, 0, 0);
            uint4 vx = make_uint4(0, 0, 0, 0);
            if (kk < N && d < hd) {
                kx = *reinterpret_cast<const uint4*>(k + (size_t) kk * (size_t) ld_k + hoff + d);
                vx = *reinterpret_cast<const uint4*>(v + (size_t) kk * (size_t) ld_v + hoff + d);
            }
            *reinterpret_cast<uint4*>(&sK[key][d]) = kx;
            *reinterpret_cast<uint4*>(&sV[key][d]) = vx;
        }
        __syncthreads();
#endif

        // 1) S = Q_warp @ K_tile^T: 8 N-tiles of 16x8 (covering 64 keys).
        float sc[8][4];
        const int lk_row = lane & 7;
        const int lk_col = ((lane >> 3) & 1) * 8;
        if constexpr (F16_ACC) {
            uint32_t sc_h[8][2];
#pragma unroll
            for (int j = 0; j < 8; ++j) { sc_h[j][0] = 0u; sc_h[j][1] = 0u; }
#pragma unroll
            for (int s = 0; s < NT; ++s) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, &sK[j * 8 + lk_row][s * 16 + lk_col]);
                    mma_m16n8k16_f16(sc_h[j][0], sc_h[j][1],
                                     qa[s][0], qa[s][1], qa[s][2], qa[s][3], b0, b1);
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 r0 = unpack_half2(sc_h[j][0]);
                const float2 r1 = unpack_half2(sc_h[j][1]);
                sc[j][0] = r0.x; sc[j][1] = r0.y;
                sc[j][2] = r1.x; sc[j][3] = r1.y;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = 0.0f; sc[j][1] = 0.0f; sc[j][2] = 0.0f; sc[j][3] = 0.0f;
            }
#pragma unroll
            for (int s = 0; s < NT; ++s) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, &sK[j * 8 + lk_row][s * 16 + lk_col]);
                    mma_m16n8k16_f32(sc[j][0], sc[j][1], sc[j][2], sc[j][3],
                                     qa[s][0], qa[s][1], qa[s][2], qa[s][3], b0, b1);
                }
            }
        }

        // 2) Exact FP32 online softmax purely in registers (4-lane quad reductions).
        float mx0 = -INFINITY, mx1 = -INFINITY;
        if (k0 + kFaBc <= N) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sc[j][0] *= log2e_scale;
                sc[j][1] *= log2e_scale;
                sc[j][2] *= log2e_scale;
                sc[j][3] *= log2e_scale;
                mx0 = fmaxf(mx0, fmaxf(sc[j][0], sc[j][1]));
                mx1 = fmaxf(mx1, fmaxf(sc[j][2], sc[j][3]));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int k_even = k0 + j * 8 + 2 * tid_in_group;
                const int k_odd = k_even + 1;
                sc[j][0] = (k_even < N) ? (sc[j][0] * log2e_scale) : -INFINITY;
                sc[j][1] = (k_odd  < N) ? (sc[j][1] * log2e_scale) : -INFINITY;
                sc[j][2] = (k_even < N) ? (sc[j][2] * log2e_scale) : -INFINITY;
                sc[j][3] = (k_odd  < N) ? (sc[j][3] * log2e_scale) : -INFINITY;
                mx0 = fmaxf(mx0, fmaxf(sc[j][0], sc[j][1]));
                mx1 = fmaxf(mx1, fmaxf(sc[j][2], sc[j][3]));
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

        const float mnew0 = fmaxf(m_row0, mx0);
        const float mnew1 = fmaxf(m_row1, mx1);
        if (k0 > 0) {
            const float corr0 = exp2f(m_row0 - mnew0);
            const float corr1 = exp2f(m_row1 - mnew1);
            l_row0 *= corr0;
            l_row1 *= corr1;
#pragma unroll
            for (int nt = 0; nt < NT * 2; ++nt) {
                o[nt][0] *= corr0;
                o[nt][1] *= corr0;
                o[nt][2] *= corr1;
                o[nt][3] *= corr1;
            }
        }
        m_row0 = mnew0;
        m_row1 = mnew1;

        // Pack P directly into 4 m16n8k16 A-fragments (zero shuffles, zero smem!).
        float sum0 = 0.0f, sum1 = 0.0f;
        uint32_t pf[4][4];
#pragma unroll
        for (int jb = 0; jb < 4; ++jb) {
            const int j0 = jb * 2;
            const int j1 = j0 + 1;
            const float p00 = exp2f(sc[j0][0] - mnew0);
            const float p01 = exp2f(sc[j0][1] - mnew0);
            const float p02 = exp2f(sc[j0][2] - mnew1);
            const float p03 = exp2f(sc[j0][3] - mnew1);
            const float p10 = exp2f(sc[j1][0] - mnew0);
            const float p11 = exp2f(sc[j1][1] - mnew0);
            const float p12 = exp2f(sc[j1][2] - mnew1);
            const float p13 = exp2f(sc[j1][3] - mnew1);
            sum0 += (p00 + p01) + (p10 + p11);
            sum1 += (p02 + p03) + (p12 + p13);
            pf[jb][0] = pack_half2(p00, p01);
            pf[jb][1] = pack_half2(p02, p03);
            pf[jb][2] = pack_half2(p10, p11);
            pf[jb][3] = pack_half2(p12, p13);
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l_row0 += sum0;
        l_row1 += sum1;

        // 3) Wait for sV (on sm_80+) and accumulate O += P @ V.
#if __CUDA_ARCH__ >= 800
        cp_async_wait<0>();
        __syncthreads();
#endif
        const int lv_row = lane & 15;
        if constexpr (F16_ACC) {
            // Per-tile FP16 MMA accumulation (2x consumer GeForce rate), paired across 2 nt tiles to hide HMMA
            // dependency latency with only 4 temp regs, then accumulated into FP32 o[nt] across tiles.
#pragma unroll
            for (int nt = 0; nt < NT * 2; nt += 2) {
                uint32_t da0 = 0u, da1 = 0u, db0 = 0u, db1 = 0u;
#pragma unroll
                for (int jb = 0; jb < 4; ++jb) {
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x2_trans(b0, b1, &sV[jb * 16 + lv_row][(nt + 0) * 8]);
                    ldmatrix_x2_trans(b2, b3, &sV[jb * 16 + lv_row][(nt + 1) * 8]);
                    mma_m16n8k16_f16(da0, da1, pf[jb][0], pf[jb][1], pf[jb][2], pf[jb][3], b0, b1);
                    mma_m16n8k16_f16(db0, db1, pf[jb][0], pf[jb][1], pf[jb][2], pf[jb][3], b2, b3);
                }
                const float2 ra0 = unpack_half2(da0), ra1 = unpack_half2(da1);
                const float2 rb0 = unpack_half2(db0), rb1 = unpack_half2(db1);
                o[nt + 0][0] += ra0.x; o[nt + 0][1] += ra0.y;
                o[nt + 0][2] += ra1.x; o[nt + 0][3] += ra1.y;
                o[nt + 1][0] += rb0.x; o[nt + 1][1] += rb0.y;
                o[nt + 1][2] += rb1.x; o[nt + 1][3] += rb1.y;
            }
        } else {
#pragma unroll
            for (int jb = 0; jb < 4; ++jb) {
#pragma unroll
                for (int nt = 0; nt < NT * 2; ++nt) {
                    uint32_t b0, b1;
                    ldmatrix_x2_trans(b0, b1, &sV[jb * 16 + lv_row][nt * 8]);
                    mma_m16n8k16_f32(o[nt][0], o[nt][1], o[nt][2], o[nt][3],
                                     pf[jb][0], pf[jb][1], pf[jb][2], pf[jb][3], b0, b1);
                }
            }
        }
    }

    // Final normalization O / l_row and coalesced float2 stores to global memory.
    const int qi0 = qw + group_id;
    const int qi1 = qw + group_id + 8;
    const float inv0 = 1.0f / l_row0;
    const float inv1 = 1.0f / l_row1;
    if (qi0 < q_end) {
        float* dst0 = out + (size_t) qi0 * (size_t) ld_o + hoff;
#pragma unroll
        for (int nt = 0; nt < NT * 2; ++nt) {
            const int d = nt * 8 + 2 * tid_in_group;
            if (d < hd) *reinterpret_cast<float2*>(dst0 + d) = make_float2(o[nt][0] * inv0, o[nt][1] * inv0);
        }
    }
    if (qi1 < q_end) {
        float* dst1 = out + (size_t) qi1 * (size_t) ld_o + hoff;
#pragma unroll
        for (int nt = 0; nt < NT * 2; ++nt) {
            const int d = nt * 8 + 2 * tid_in_group;
            if (d < hd) *reinterpret_cast<float2*>(dst1 + d) = make_float2(o[nt][2] * inv1, o[nt][3] * inv1);
        }
    }
#else
    (void) q; (void) k; (void) v; (void) out; (void) N; (void) q0; (void) qc; (void) H; (void) hd;
    (void) ld_q; (void) ld_k; (void) ld_v; (void) ld_o; (void) extra_scale;
#endif
}

template <bool F16_ACC>
inline void launch_attn_fa_cuda_impl(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, float* out,
    int N, int q0, int qc, int H, int hd,
    int ld_q, int ld_k, int ld_v, int ld_o,
    float extra_scale, cudaStream_t stream) {
    const int NT = (hd + 15) / 16;
    constexpr int kFaBr = fa_cuda_detail::kFaBrFor<F16_ACC>;
    constexpr int kFaThreads = fa_cuda_detail::kFaThreadsFor<F16_ACC>;
    const dim3 grid((unsigned) ((qc + kFaBr - 1) / kFaBr), (unsigned) H);
    switch (NT) {
        case 1: k_attn_fa_cuda<1, F16_ACC><<<grid, kFaThreads, 0, stream>>>(q, k, v, out, N, q0, qc, H, hd, ld_q, ld_k, ld_v, ld_o, extra_scale); break;
        case 2: k_attn_fa_cuda<2, F16_ACC><<<grid, kFaThreads, 0, stream>>>(q, k, v, out, N, q0, qc, H, hd, ld_q, ld_k, ld_v, ld_o, extra_scale); break;
        case 3: k_attn_fa_cuda<3, F16_ACC><<<grid, kFaThreads, 0, stream>>>(q, k, v, out, N, q0, qc, H, hd, ld_q, ld_k, ld_v, ld_o, extra_scale); break;
        case 4: k_attn_fa_cuda<4, F16_ACC><<<grid, kFaThreads, 0, stream>>>(q, k, v, out, N, q0, qc, H, hd, ld_q, ld_k, ld_v, ld_o, extra_scale); break;
        case 5: k_attn_fa_cuda<5, F16_ACC><<<grid, kFaThreads, 0, stream>>>(q, k, v, out, N, q0, qc, H, hd, ld_q, ld_k, ld_v, ld_o, extra_scale); break;
        default: k_attn_fa_cuda<6, F16_ACC><<<grid, kFaThreads, 0, stream>>>(q, k, v, out, N, q0, qc, H, hd, ld_q, ld_k, ld_v, ld_o, extra_scale); break;
    }
}

inline int fa_cuda_br(bool f16_acc) {
    return f16_acc ? fa_cuda_detail::kFaBrFor<true> : fa_cuda_detail::kFaBrFor<false>;
}

inline void launch_attn_fa_cuda(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, float* out,
    int N, int q0, int qc, int H, int hd,
    int ld_q, int ld_k, int ld_v, int ld_o,
    float extra_scale = 1.0f, bool f16_acc = false, cudaStream_t stream = nullptr) {
    if (N <= 0 || qc <= 0 || H <= 0) return;
    if (f16_acc) launch_attn_fa_cuda_impl<true>(q, k, v, out, N, q0, qc, H, hd, ld_q, ld_k, ld_v, ld_o, extra_scale, stream);
    else launch_attn_fa_cuda_impl<false>(q, k, v, out, N, q0, qc, H, hd, ld_q, ld_k, ld_v, ld_o, extra_scale, stream);
}

// Descriptor for one query CTA in varlen multi-image FlashAttention.
struct FaBlockDesc {
    int img_start;  // patch offset of this image in the packed [N_total][ld] Q/K/V/out buffers
    int img_len;    // N_b (number of patches of this image)
    int q_off;      // local query start inside [0, img_len), multiple of kFaBrFor<F16_ACC>
};

// Varlen multi-image FlashAttention: each CTA processes one (image, query-tile, head) independently with zero
// cross-image attention leakage and bit-for-bit identical math to single-image k_attn_fa_cuda.
template <int NT, bool F16_ACC>
__global__ void __launch_bounds__(F16_ACC ? 256 : 128) k_attn_fa_cuda_varlen(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    float* __restrict__ out,
    const FaBlockDesc* __restrict__ descs,
    int H, int hd,
    int ld_q, int ld_k, int ld_v, int ld_o,
    float extra_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace fa_cuda_detail;
    (void) H;
    constexpr int kFaThreads = kFaThreadsFor<F16_ACC>;
    constexpr int DP = NT * 16;
    constexpr int STRIDE = DP + 8;
    constexpr int CH = DP / 8;
    constexpr float kLog2e = 1.4426950408889634f;
    const float log2e_scale = kLog2e * extra_scale;

    alignas(16) __shared__ uint16_t sK[kFaBc][STRIDE];
    alignas(16) __shared__ uint16_t sV[kFaBc][STRIDE];

    const FaBlockDesc desc = descs[blockIdx.x];
    const int img_start = desc.img_start;
    const int N_img = desc.img_len;
    const int h = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int qw = img_start + desc.q_off + warp * 16;
    const int q_end = img_start + N_img;
    const size_t hoff = (size_t) h * (size_t) hd;

    uint32_t qa[NT][4];
    {
        const int qi0 = qw + group_id;
        const int qi1 = qw + group_id + 8;
        const bool ok0 = qi0 < q_end;
        const bool ok1 = qi1 < q_end;
        const uint16_t* qr0 = ok0 ? (q + (size_t) qi0 * (size_t) ld_q + hoff) : nullptr;
        const uint16_t* qr1 = ok1 ? (q + (size_t) qi1 * (size_t) ld_q + hoff) : nullptr;
#pragma unroll
        for (int s = 0; s < NT; ++s) {
            const int c0 = s * 16 + 2 * tid_in_group;
            const int c1 = c0 + 8;
            qa[s][0] = (ok0 && c0 < hd) ? *reinterpret_cast<const uint32_t*>(qr0 + c0) : 0u;
            qa[s][1] = (ok1 && c0 < hd) ? *reinterpret_cast<const uint32_t*>(qr1 + c0) : 0u;
            qa[s][2] = (ok0 && c1 < hd) ? *reinterpret_cast<const uint32_t*>(qr0 + c1) : 0u;
            qa[s][3] = (ok1 && c1 < hd) ? *reinterpret_cast<const uint32_t*>(qr1 + c1) : 0u;
        }
    }

    float o[NT * 2][4];
#pragma unroll
    for (int nt = 0; nt < NT * 2; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }
    float m_row0 = -INFINITY, m_row1 = -INFINITY;
    float l_row0 = 0.0f, l_row1 = 0.0f;

    for (int k0 = 0; k0 < N_img; k0 += kFaBc) {
        if (k0 > 0) __syncthreads();

#if __CUDA_ARCH__ >= 800
#pragma unroll
        for (int i = threadIdx.x; i < kFaBc * CH; i += kFaThreads) {
            const int key = i / CH;
            const int d = (i % CH) * 8;
            const int kk_local = k0 + key;
            if (kk_local < N_img && d < hd) {
                const int kk_global = img_start + kk_local;
                cp_async_cg_16(&sK[key][d], k + (size_t) kk_global * (size_t) ld_k + hoff + d);
            } else {
                *reinterpret_cast<uint4*>(&sK[key][d]) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
#pragma unroll
        for (int i = threadIdx.x; i < kFaBc * CH; i += kFaThreads) {
            const int key = i / CH;
            const int d = (i % CH) * 8;
            const int kk_local = k0 + key;
            if (kk_local < N_img && d < hd) {
                const int kk_global = img_start + kk_local;
                cp_async_cg_16(&sV[key][d], v + (size_t) kk_global * (size_t) ld_v + hoff + d);
            } else {
                *reinterpret_cast<uint4*>(&sV[key][d]) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
#else
#pragma unroll
        for (int i = threadIdx.x; i < kFaBc * CH; i += kFaThreads) {
            const int key = i / CH;
            const int d = (i % CH) * 8;
            const int kk_local = k0 + key;
            uint4 kx = make_uint4(0, 0, 0, 0);
            uint4 vx = make_uint4(0, 0, 0, 0);
            if (kk_local < N_img && d < hd) {
                const int kk_global = img_start + kk_local;
                kx = *reinterpret_cast<const uint4*>(k + (size_t) kk_global * (size_t) ld_k + hoff + d);
                vx = *reinterpret_cast<const uint4*>(v + (size_t) kk_global * (size_t) ld_v + hoff + d);
            }
            *reinterpret_cast<uint4*>(&sK[key][d]) = kx;
            *reinterpret_cast<uint4*>(&sV[key][d]) = vx;
        }
        __syncthreads();
#endif

        float sc[8][4];
        const int lk_row = lane & 7;
        const int lk_col = ((lane >> 3) & 1) * 8;
        if constexpr (F16_ACC) {
            uint32_t sc_h[8][2];
#pragma unroll
            for (int j = 0; j < 8; ++j) { sc_h[j][0] = 0u; sc_h[j][1] = 0u; }
#pragma unroll
            for (int s = 0; s < NT; ++s) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, &sK[j * 8 + lk_row][s * 16 + lk_col]);
                    mma_m16n8k16_f16(sc_h[j][0], sc_h[j][1],
                                     qa[s][0], qa[s][1], qa[s][2], qa[s][3], b0, b1);
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 r0 = unpack_half2(sc_h[j][0]);
                const float2 r1 = unpack_half2(sc_h[j][1]);
                sc[j][0] = r0.x; sc[j][1] = r0.y;
                sc[j][2] = r1.x; sc[j][3] = r1.y;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = 0.0f; sc[j][1] = 0.0f; sc[j][2] = 0.0f; sc[j][3] = 0.0f;
            }
#pragma unroll
            for (int s = 0; s < NT; ++s) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, &sK[j * 8 + lk_row][s * 16 + lk_col]);
                    mma_m16n8k16_f32(sc[j][0], sc[j][1], sc[j][2], sc[j][3],
                                     qa[s][0], qa[s][1], qa[s][2], qa[s][3], b0, b1);
                }
            }
        }

        float mx0 = -INFINITY, mx1 = -INFINITY;
        if (k0 + kFaBc <= N_img) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sc[j][0] *= log2e_scale;
                sc[j][1] *= log2e_scale;
                sc[j][2] *= log2e_scale;
                sc[j][3] *= log2e_scale;
                mx0 = fmaxf(mx0, fmaxf(sc[j][0], sc[j][1]));
                mx1 = fmaxf(mx1, fmaxf(sc[j][2], sc[j][3]));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int k_even = k0 + j * 8 + 2 * tid_in_group;
                const int k_odd = k_even + 1;
                sc[j][0] = (k_even < N_img) ? (sc[j][0] * log2e_scale) : -INFINITY;
                sc[j][1] = (k_odd  < N_img) ? (sc[j][1] * log2e_scale) : -INFINITY;
                sc[j][2] = (k_even < N_img) ? (sc[j][2] * log2e_scale) : -INFINITY;
                sc[j][3] = (k_odd  < N_img) ? (sc[j][3] * log2e_scale) : -INFINITY;
                mx0 = fmaxf(mx0, fmaxf(sc[j][0], sc[j][1]));
                mx1 = fmaxf(mx1, fmaxf(sc[j][2], sc[j][3]));
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

        const float mnew0 = fmaxf(m_row0, mx0);
        const float mnew1 = fmaxf(m_row1, mx1);
        if (k0 > 0) {
            const float corr0 = exp2f(m_row0 - mnew0);
            const float corr1 = exp2f(m_row1 - mnew1);
            l_row0 *= corr0;
            l_row1 *= corr1;
#pragma unroll
            for (int nt = 0; nt < NT * 2; ++nt) {
                o[nt][0] *= corr0;
                o[nt][1] *= corr0;
                o[nt][2] *= corr1;
                o[nt][3] *= corr1;
            }
        }
        m_row0 = mnew0;
        m_row1 = mnew1;

        float sum0 = 0.0f, sum1 = 0.0f;
        uint32_t pf[4][4];
#pragma unroll
        for (int jb = 0; jb < 4; ++jb) {
            const int j0 = jb * 2;
            const int j1 = j0 + 1;
            const float p00 = exp2f(sc[j0][0] - mnew0);
            const float p01 = exp2f(sc[j0][1] - mnew0);
            const float p02 = exp2f(sc[j0][2] - mnew1);
            const float p03 = exp2f(sc[j0][3] - mnew1);
            const float p10 = exp2f(sc[j1][0] - mnew0);
            const float p11 = exp2f(sc[j1][1] - mnew0);
            const float p12 = exp2f(sc[j1][2] - mnew1);
            const float p13 = exp2f(sc[j1][3] - mnew1);
            sum0 += (p00 + p01) + (p10 + p11);
            sum1 += (p02 + p03) + (p12 + p13);
            pf[jb][0] = pack_half2(p00, p01);
            pf[jb][1] = pack_half2(p02, p03);
            pf[jb][2] = pack_half2(p10, p11);
            pf[jb][3] = pack_half2(p12, p13);
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l_row0 += sum0;
        l_row1 += sum1;

#if __CUDA_ARCH__ >= 800
        cp_async_wait<0>();
        __syncthreads();
#endif
        const int lv_row = lane & 15;
        if constexpr (F16_ACC) {
#pragma unroll
            for (int nt = 0; nt < NT * 2; nt += 2) {
                uint32_t da0 = 0u, da1 = 0u, db0 = 0u, db1 = 0u;
#pragma unroll
                for (int jb = 0; jb < 4; ++jb) {
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x2_trans(b0, b1, &sV[jb * 16 + lv_row][(nt + 0) * 8]);
                    ldmatrix_x2_trans(b2, b3, &sV[jb * 16 + lv_row][(nt + 1) * 8]);
                    mma_m16n8k16_f16(da0, da1, pf[jb][0], pf[jb][1], pf[jb][2], pf[jb][3], b0, b1);
                    mma_m16n8k16_f16(db0, db1, pf[jb][0], pf[jb][1], pf[jb][2], pf[jb][3], b2, b3);
                }
                const float2 ra0 = unpack_half2(da0), ra1 = unpack_half2(da1);
                const float2 rb0 = unpack_half2(db0), rb1 = unpack_half2(db1);
                o[nt + 0][0] += ra0.x; o[nt + 0][1] += ra0.y;
                o[nt + 0][2] += ra1.x; o[nt + 0][3] += ra1.y;
                o[nt + 1][0] += rb0.x; o[nt + 1][1] += rb0.y;
                o[nt + 1][2] += rb1.x; o[nt + 1][3] += rb1.y;
            }
        } else {
#pragma unroll
            for (int jb = 0; jb < 4; ++jb) {
#pragma unroll
                for (int nt = 0; nt < NT * 2; ++nt) {
                    uint32_t b0, b1;
                    ldmatrix_x2_trans(b0, b1, &sV[jb * 16 + lv_row][nt * 8]);
                    mma_m16n8k16_f32(o[nt][0], o[nt][1], o[nt][2], o[nt][3],
                                     pf[jb][0], pf[jb][1], pf[jb][2], pf[jb][3], b0, b1);
                }
            }
        }
    }

    const int qi0 = qw + group_id;
    const int qi1 = qw + group_id + 8;
    const float inv0 = 1.0f / l_row0;
    const float inv1 = 1.0f / l_row1;
    if (qi0 < q_end) {
        float* dst0 = out + (size_t) qi0 * (size_t) ld_o + hoff;
#pragma unroll
        for (int nt = 0; nt < NT * 2; ++nt) {
            const int d = nt * 8 + 2 * tid_in_group;
            if (d < hd) *reinterpret_cast<float2*>(dst0 + d) = make_float2(o[nt][0] * inv0, o[nt][1] * inv0);
        }
    }
    if (qi1 < q_end) {
        float* dst1 = out + (size_t) qi1 * (size_t) ld_o + hoff;
#pragma unroll
        for (int nt = 0; nt < NT * 2; ++nt) {
            const int d = nt * 8 + 2 * tid_in_group;
            if (d < hd) *reinterpret_cast<float2*>(dst1 + d) = make_float2(o[nt][2] * inv1, o[nt][3] * inv1);
        }
    }
#else
    (void) q; (void) k; (void) v; (void) out; (void) descs; (void) H; (void) hd;
    (void) ld_q; (void) ld_k; (void) ld_v; (void) ld_o; (void) extra_scale;
#endif
}

template <bool F16_ACC>
inline void launch_attn_fa_cuda_varlen_impl(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, float* out,
    const FaBlockDesc* descs, int total_blocks, int H, int hd,
    int ld_q, int ld_k, int ld_v, int ld_o,
    float extra_scale, cudaStream_t stream) {
    const int NT = (hd + 15) / 16;
    constexpr int kFaThreads = fa_cuda_detail::kFaThreadsFor<F16_ACC>;
    const dim3 grid((unsigned) total_blocks, (unsigned) H);
    switch (NT) {
        case 1: k_attn_fa_cuda_varlen<1, F16_ACC><<<grid, kFaThreads, 0, stream>>>(q, k, v, out, descs, H, hd, ld_q, ld_k, ld_v, ld_o, extra_scale); break;
        case 2: k_attn_fa_cuda_varlen<2, F16_ACC><<<grid, kFaThreads, 0, stream>>>(q, k, v, out, descs, H, hd, ld_q, ld_k, ld_v, ld_o, extra_scale); break;
        case 3: k_attn_fa_cuda_varlen<3, F16_ACC><<<grid, kFaThreads, 0, stream>>>(q, k, v, out, descs, H, hd, ld_q, ld_k, ld_v, ld_o, extra_scale); break;
        case 4: k_attn_fa_cuda_varlen<4, F16_ACC><<<grid, kFaThreads, 0, stream>>>(q, k, v, out, descs, H, hd, ld_q, ld_k, ld_v, ld_o, extra_scale); break;
        case 5: k_attn_fa_cuda_varlen<5, F16_ACC><<<grid, kFaThreads, 0, stream>>>(q, k, v, out, descs, H, hd, ld_q, ld_k, ld_v, ld_o, extra_scale); break;
        default: k_attn_fa_cuda_varlen<6, F16_ACC><<<grid, kFaThreads, 0, stream>>>(q, k, v, out, descs, H, hd, ld_q, ld_k, ld_v, ld_o, extra_scale); break;
    }
}

inline void launch_attn_fa_cuda_varlen(
    const uint16_t* q, const uint16_t* k, const uint16_t* v, float* out,
    const FaBlockDesc* descs, int total_blocks, int H, int hd,
    int ld_q, int ld_k, int ld_v, int ld_o,
    float extra_scale = 1.0f, bool f16_acc = false, cudaStream_t stream = nullptr) {
    if (total_blocks <= 0 || H <= 0) return;
    if (f16_acc) launch_attn_fa_cuda_varlen_impl<true>(q, k, v, out, descs, total_blocks, H, hd, ld_q, ld_k, ld_v, ld_o, extra_scale, stream);
    else launch_attn_fa_cuda_varlen_impl<false>(q, k, v, out, descs, total_blocks, H, hd, ld_q, ld_k, ld_v, ld_o, extra_scale, stream);
}

}  // namespace strata_vit

#endif  // !defined(STRATA_VIT_HIP)
