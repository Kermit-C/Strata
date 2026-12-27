// tools/vision/own/vit_gpu.cu - see vit_gpu.h.  One source for CUDA and HIP (STRATA_VIT_HIP maps the few runtime / BLAS names).
#include "vit_gpu.h"
#include "vit_f16.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(STRATA_VIT_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#if defined(STRATA_VIT_HIPBLASLT)
// hipBLASLt for the matrix products (STRATA_VIT_LT / STRATA_VIT_LT_ATT, off by default): on gfx1151 the package's rocBLAS carries only its generic
// fallback kernels, and the products took 1.7 to 3.0 times mtmd-HIP's whole picture (RESULTS-OWN-3V.md 12.14, section 14)
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <map>
#include <tuple>
#endif
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaGetErrorString hipGetErrorString
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaSetDevice hipSetDevice
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemcpy hipMemcpy
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemset hipMemset
#define cudaGetLastError hipGetLastError
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaMemGetInfo hipMemGetInfo
#define cudaDataType_t hipDataType
#define cublasHandle_t hipblasHandle_t
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasStatus_t hipblasStatus_t
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUDA_R_32F HIP_R_32F
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_16BF HIP_R_16BF
#define VIT_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define VIT_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#define cublasGemmEx hipblasGemmEx
#define cublasGemmStridedBatchedEx hipblasGemmStridedBatchedEx
#define VIT_SHFL_XOR(v, m) __shfl_xor((v), (m))
#else
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <map>
#include <tuple>
#include "vit_gpu_fa.cuh"
#define VIT_COMPUTE_32F CUBLAS_COMPUTE_32F
#define VIT_GEMM_DEFAULT CUBLAS_GEMM_DEFAULT
#define VIT_SHFL_XOR(v, m) __shfl_xor_sync(0xffffffffu, (v), (m))
#endif

namespace strata_vit {

namespace {

// the 16-bit kind a GEMM's input takes (its weight's).  K_BH: a BF16 matrix held as F16 (every BF16 value of the weights' and activations' range is an F16 value;
// the activations are rounded to BF16 first, so the products see the BF16 values): STRATA_VIT_BF16_AS_F16=1 (gfx1151's default until 0.2.16).
// K_HF: a BF16 matrix held as F16 with the activations written as F16 directly (clamped to +-65,504), the default for BF16 matrices on every card: BF16's 7-bit
// mantissa on the inputs of the 27 blocks' products left 50 picture tokens of 12,308 under cosine 0.99 against the float32 reference on the CUDA reader,
// 10 bits (F16) none in a CPU emulation (RESULTS-OWN-B18.md BLOCKS 16-18).  A matrix with a weight beyond F16's range stays K_BF16.
enum Kind { K_F32 = 0, K_F16 = 1, K_BF16 = 2, K_BH = 3, K_HF = 4 };

struct DevW {            // a weight matrix [rows = out][cols = in] on the device
    void* p = nullptr;
    Kind kind = K_BF16;
    int rows = 0, cols = 0;
    bool is_q8 = false;  // #6470: stored as raw Q8_0 blocks (34 bytes per 32 weights), dequantized into d_q8_f16 before GEMM
};

struct DevLayer {
    float *ln1_w = nullptr, *ln1_b = nullptr, *ln2_w = nullptr, *ln2_b = nullptr, *qkv_b = nullptr, *o_b = nullptr, *up_b = nullptr, *down_b = nullptr;
    uint16_t* up_b16 = nullptr;   // F16 copy of up_b for cuBLASLt fused GELU_BIAS (allocated only when STRATA_VIT_CUBLASLT is active)
    DevW qkv, o, up, down;
};

__device__ __forceinline__ uint16_t f_to_bf16(float f) {          // round to nearest even
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);   // NaN stays NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ uint16_t f_to_f16bits(float f) { return __half_as_ushort(__float2half_rn(f)); }

__device__ __forceinline__ void store_kind(void* out, size_t i, float v, int kind) {
    if (kind == K_F32) ((float*) out)[i] = v;
    else if (kind == K_F16) ((uint16_t*) out)[i] = f_to_f16bits(v);
    else if (kind == K_BH) ((uint16_t*) out)[i] = f_to_f16bits(__uint_as_float((uint32_t) f_to_bf16(v) << 16));
    else if (kind == K_HF) ((uint16_t*) out)[i] = f_to_f16bits(f16_clamp(v));
    else ((uint16_t*) out)[i] = f_to_bf16(v);
}


// block-wide sum of one float per thread (blockDim.x a multiple of the warp size, at most 1024)
__device__ float block_sum(float v) {
    __shared__ float red[32];
    const int lane = threadIdx.x % warpSize, wid = threadIdx.x / warpSize;
    for (int o = warpSize / 2; o > 0; o >>= 1) v += VIT_SHFL_XOR(v, o);
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + warpSize - 1) / warpSize;
    v = lane < nw ? red[lane] : 0.0f;
    for (int o = warpSize / 2; o > 0; o >>= 1) v += VIT_SHFL_XOR(v, o);
    return v;
}


// x[t] += patch bias + the position table resized (bilinear, align corners: ggml's maths, in float) to the token's grid position
__global__ void k_patch_post(float* __restrict__ x, const float* __restrict__ bias, const float* __restrict__ pos, int G, int pw, int ph, int nbx, int D) {
    const int t = blockIdx.x, b = t / 4, r = t % 4;
    const int ty = 2 * (b / nbx) + r / 2, tx = 2 * (b % nbx) + r % 2;
    float sfx = (float) pw / G, sfy = (float) ph / G;
    if (pw > 1 && G > 1) sfx = (float) (pw - 1) / (G - 1);
    if (ph > 1 && G > 1) sfy = (float) (ph - 1) / (G - 1);
    const float fy = (float) ty / sfy, fx = (float) tx / sfx;
    int y0 = (int) floorf(fy), x0 = (int) floorf(fx), y1 = y0 + 1, x1 = x0 + 1;
    y0 = max(0, min(y0, G - 1)); y1 = max(0, min(y1, G - 1));
    x0 = max(0, min(x0, G - 1)); x1 = max(0, min(x1, G - 1));
    const float dy = fmaxf(0.0f, fminf(fy - (float) y0, 1.0f)), dx = fmaxf(0.0f, fminf(fx - (float) x0, 1.0f));
    const float* a = pos + ((size_t) y0 * G + x0) * D;
    const float* bb = pos + ((size_t) y0 * G + x1) * D;
    const float* c = pos + ((size_t) y1 * G + x0) * D;
    const float* d = pos + ((size_t) y1 * G + x1) * D;
    float* xr = x + (size_t) t * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        xr[i] += bias[i] + (a[i] * (1 - dx) * (1 - dy) + bb[i] * dx * (1 - dy) + c[i] * (1 - dx) * dy + d[i] * dx * dy);
}

// out = LayerNorm(x) * w + b, into `kind`
__global__ void k_layernorm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float eps, int D, void* out, int kind) {
    const float* xr = x + (size_t) blockIdx.x * D;
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s) / (float) D;
    float v = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { const float d = xr[i] - mean; v += d * d; }
    const float scale = rsqrtf(block_sum(v) / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) store_kind(out, (size_t) blockIdx.x * D + i, (xr[i] - mean) * scale * w[i] + b[i], kind);
}

// y [rows][3D] (the fused qkv product of the tokens row0 ..) + bias -> q, k (rotary applied), v, each [N][D] in F16 (as ggml's flash attention holds
// them).  Pair j of a head is (j, j + hd/2); j < hd/4 turns with the token's row, the others with its column.
__global__ void k_qkv_rope(const float* __restrict__ y, const float* __restrict__ bias, int row0, int nbx, int heads, int hd, float theta_scale, float qscale,
                           uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v) {
    const int t = row0 + blockIdx.x, D = heads * hd, half = hd / 2, quarter = hd / 4;
    const int b = t / 4, r = t % 4;
    const int ty = 2 * (b / nbx) + r / 2, tx = 2 * (b % nbx) + r % 2;
    const float* yr = y + (size_t) blockIdx.x * 3 * D;
    for (int i = threadIdx.x; i < 2 * heads * half; i += blockDim.x) {
        const int part = i / (heads * half), rem = i % (heads * half), h = rem / half, j = rem % half;
        const int base = part * D + h * hd;
        const float a = yr[base + j] + bias[base + j], c = yr[base + j + half] + bias[base + j + half];
        const float freq = powf(theta_scale, (float) (j % quarter));
        float sn, cs;
        sincosf((float) (j < quarter ? ty : tx) * freq, &sn, &cs);
        uint16_t* dst = (part == 0 ? q : k) + (size_t) t * D + h * hd;
        const float sc = part == 0 ? qscale : 1.0f;        // the attention's 1/sqrt(head size) goes into q: the scores are then smaller, and an F16 score keeps more digits
        dst[j] = f_to_f16bits((a * cs - c * sn) * sc);
        dst[j + half] = f_to_f16bits((a * sn + c * cs) * sc);
    }
    for (int e = threadIdx.x; e < D; e += blockDim.x) v[(size_t) t * D + e] = f_to_f16bits(yr[2 * D + e] + bias[2 * D + e]);
}

// In place: a row of n F16 scores (the scale is already in q) becomes the row of probabilities, F16.  One block (256 threads) per row; the row is held in
// registers (at most 256 * kSoftmaxPer = 16,384 scores), read once and written once.
constexpr int kSoftmaxThreads = 256, kSoftmaxPer = 64;
// T threads and PER scores per thread (T * PER >= n): a short row (a small picture) gets a small block and a short loop, as the long loop with its
// predicated steps cost a 93-token picture 9 of its 26 ms
template <int T, int PER>
__global__ void __launch_bounds__(T) k_softmax_rows(uint16_t* __restrict__ S, int n, int ld) {
    uint16_t* s = S + (size_t) blockIdx.x * ld;
    __shared__ float red[32];
    const int lane = threadIdx.x % warpSize, wid = threadIdx.x / warpSize, nw = (blockDim.x + warpSize - 1) / warpSize;
    float v[PER];
    float m = -FLT_MAX;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int j = threadIdx.x + k * T;
        v[k] = j < n ? __half2float(__ushort_as_half(s[j])) : -FLT_MAX;
        m = fmaxf(m, v[k]);
    }
    for (int o = warpSize / 2; o > 0; o >>= 1) m = fmaxf(m, VIT_SHFL_XOR(m, o));
    if (lane == 0) red[wid] = m;
    __syncthreads();
    m = lane < nw ? red[lane] : -FLT_MAX;
    for (int o = warpSize / 2; o > 0; o >>= 1) m = fmaxf(m, VIT_SHFL_XOR(m, o));
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int j = threadIdx.x + k * T;
        v[k] = j < n ? expf(v[k] - m) : 0.0f;
        sum += v[k];
    }
    for (int o = warpSize / 2; o > 0; o >>= 1) sum += VIT_SHFL_XOR(sum, o);
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    sum = lane < nw ? red[lane] : 0.0f;
    for (int o = warpSize / 2; o > 0; o >>= 1) sum += VIT_SHFL_XOR(sum, o);
    const float inv = 1.0f / sum;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int j = threadIdx.x + k * T;
        if (j < n) s[j] = f_to_f16bits(v[k] * inv);
    }
}

// launches the short-row kernel with the smallest block and loop that hold n scores (n <= 256 * 64)
static void softmax_rows(uint16_t* S, int n, int ld, int rows) {
    if (n <= 128) k_softmax_rows<64, 2><<<rows, 64>>>(S, n, ld);
    else if (n <= 512) k_softmax_rows<64, 8><<<rows, 64>>>(S, n, ld);
    else if (n <= 1024) k_softmax_rows<128, 8><<<rows, 128>>>(S, n, ld);
    else if (n <= 4096) k_softmax_rows<256, 16><<<rows, 256>>>(S, n, ld);
    else k_softmax_rows<256, 64><<<rows, 256>>>(S, n, ld);
}

// The same for a row too long to hold in registers (more than 16,384 patches: a picture of 4,096 image tokens or more): three passes over the row in memory.
__global__ void __launch_bounds__(kSoftmaxThreads) k_softmax_rows_long(uint16_t* __restrict__ S, int n, int ld) {
    uint16_t* s = S + (size_t) blockIdx.x * ld;
    __shared__ float red[32];
    const int lane = threadIdx.x % warpSize, wid = threadIdx.x / warpSize, nw = (blockDim.x + warpSize - 1) / warpSize;
    float m = -FLT_MAX;
    for (int j = threadIdx.x; j < n; j += blockDim.x) m = fmaxf(m, __half2float(__ushort_as_half(s[j])));
    for (int o = warpSize / 2; o > 0; o >>= 1) m = fmaxf(m, VIT_SHFL_XOR(m, o));
    if (lane == 0) red[wid] = m;
    __syncthreads();
    m = lane < nw ? red[lane] : -FLT_MAX;
    for (int o = warpSize / 2; o > 0; o >>= 1) m = fmaxf(m, VIT_SHFL_XOR(m, o));
    __syncthreads();
    float sum = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) sum += expf(__half2float(__ushort_as_half(s[j])) - m);
    for (int o = warpSize / 2; o > 0; o >>= 1) sum += VIT_SHFL_XOR(sum, o);
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    sum = lane < nw ? red[lane] : 0.0f;
    for (int o = warpSize / 2; o > 0; o >>= 1) sum += VIT_SHFL_XOR(sum, o);
    const float inv = 1.0f / sum;
    for (int j = threadIdx.x; j < n; j += blockDim.x) s[j] = f_to_f16bits(expf(__half2float(__ushort_as_half(s[j])) - m) * inv);
}

// y[i] rounded to the 16-bit kind and back (STRATA_VIT_REF_ROUND: ggml's GPU matrix product hands back its result in the weight's 16-bit type)
__global__ void k_round(float* __restrict__ y, size_t n, int kind) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = y[i];
        y[i] = kind == K_F16 ? __half2float(__float2half_rn(v)) : __uint_as_float((uint32_t) f_to_bf16(v) << 16);   // K_BF16, K_BH and K_HF: BF16
    }
}

// BF16 weights to F16 in place (K_HF): exact inside F16's range, F16's round to nearest even under 2^-14 (matrices with a weight beyond the range stay BF16)
__global__ void k_bf16_to_f16(uint16_t* __restrict__ p, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        p[i] = f_to_f16bits(__uint_as_float((uint32_t) p[i] << 16));
}

// n floats to the 16-bit kind
__global__ void k_cast(const float* __restrict__ in, size_t n, void* out, int kind) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) store_kind(out, i, in[i], kind);
}

// n 16-bit values (K_F16: F16, else BF16) to float32 (HIP STRATA_VIT_HPA16 / CUDA STRATA_VIT_GEMM_F16ACC)
__global__ void k_widen16(const uint16_t* __restrict__ in, size_t n, float* __restrict__ out, int kind) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        out[i] = kind == K_F16 ? __half2float(__ushort_as_half(in[i])) : __uint_as_float((uint32_t) in[i] << 16);
}

#if defined(STRATA_VIT_HIP)

// The fused attention for gfx11 (RDNA3 / RDNA3.5: gfx1100-1103, gfx1150, gfx1151; STRATA_VIT_FA=1): S = Q K^T, the softmax and O = P V of a chunk of queries for
// every head in one launch, flash-attention style, with the gfx11 WMMA instruction (16x16x16, F16 in, float32 accumulate, wave32).  One block = 4 waves =
// 64 queries of one head; each wave owns 16 queries and walks the keys in tiles of kFaKeys.  Per tile: the scores of the wave's 16 queries (float32, never
// rounded to 16 bits), an online softmax in float32 (running row maximum and sum, expf), P rounded to F16 for the second product, O += P V in float32
// registers.  The head size is padded with zeros to NT * 16 (72 -> 80).  O / row sum goes to ctx in float32.  No atomics, a fixed key order: the result is
// the same on every run.  q is already scaled by 1 / sqrt(head size) (k_qkv_rope).  The WMMA fragment layouts (wave32): A: lane l holds row l % 16, 16
// consecutive K values; B: lane l holds column l % 16, 16 consecutive K values; C / D (float32): lane l holds column l % 16, rows 2 * e + l / 16, e = 0..7.
constexpr int kFaQ = 64, kFaKeys = 64;
#if defined(__GFX11__)
typedef _Float16 vit_half16 __attribute__((ext_vector_type(16)));
typedef float vit_float8 __attribute__((ext_vector_type(8)));
// 16 consecutive F16 values from a 16-byte aligned address, as two 128-bit loads
__device__ __forceinline__ vit_half16 fa_ld16(const _Float16* p) {
    const uint4 x0 = *(const uint4*) p, x1 = *(const uint4*) (p + 8);
    vit_half16 r;
    __builtin_memcpy(&r, &x0, 16);
    __builtin_memcpy((char*) &r + 16, &x1, 16);
    return r;
}
#endif
// Tuning round 1 (11-11): K and V reach LDS by 128-bit global loads (8 F16 values; the head size must be a multiple of 8), the fragments leave LDS by
// 128-bit loads (LDS rows padded by 8 values to stay 16-byte aligned and to shift the banks), 64-key tiles, exp2f with log2(e) folded into the scores,
// and the P exchange inside a wave (a wave barrier with LDS fences, not a block barrier).
template <int NT>
__global__ void __launch_bounds__(128) k_attn_fa_gfx11(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
                                                       float* __restrict__ ctx, int N, int q0, int qc, int D, int hd) {
#if defined(__GFX11__)
    constexpr int DP = NT * 16, SKP = DP + 8, KP = kFaKeys + 8, CH = DP / 8;
    constexpr float kLog2e = 1.4426950408889634f;
    __shared__ __attribute__((aligned(16))) _Float16 sK[kFaKeys][SKP];      // the key tile, row = key
    __shared__ __attribute__((aligned(16))) _Float16 sVt[DP][KP];           // the value tile transposed, row = head dimension
    __shared__ __attribute__((aligned(16))) _Float16 sP[4][16][KP];         // each wave's probabilities, row = query
    const int h = blockIdx.y, wave = threadIdx.x / 32, lane = threadIdx.x % 32, l16 = lane % 16, hi = lane / 16;
    const int qw = q0 + blockIdx.x * kFaQ + wave * 16;           // this wave's first query
    const size_t hoff = (size_t) h * hd;
    // the wave's Q as NT A fragments: row l16 = query qw + l16, columns 16 * s .. 16 * s + 15 of the head
    vit_half16 qa[NT];
    {
        const int qi = qw + l16;
        const bool ok = qi < q0 + qc;
        const _Float16* qr = (const _Float16*) q + (size_t) qi * D + hoff;
        for (int s = 0; s < NT; ++s)
            for (int e = 0; e < 16; ++e) {
                const int d = s * 16 + e;
                qa[s][e] = (ok && d < hd) ? qr[d] : (_Float16) 0.0f;
            }
    }
    vit_float8 o[NT];
    for (int t = 0; t < NT; ++t) o[t] = vit_float8{0, 0, 0, 0, 0, 0, 0, 0};
    float mrow[8], lrow[8];                          // rows 2 * e + hi of the wave's 16 queries; the maximum in log2 units
    for (int e = 0; e < 8; ++e) { mrow[e] = -INFINITY; lrow[e] = 0.0f; }
    for (int k0 = 0; k0 < N; k0 += kFaKeys) {
        __syncthreads();                             // the previous tile is used up
        for (int i = threadIdx.x; i < kFaKeys * CH; i += blockDim.x) {
            const int key = i / CH, d = (i % CH) * 8, kk = k0 + key;
            uint4 kx = make_uint4(0, 0, 0, 0), vx = make_uint4(0, 0, 0, 0);
            if (kk < N && d < hd) {
                const size_t g = (size_t) kk * D + hoff + d;
                kx = *(const uint4*) (k + g);
                vx = *(const uint4*) (v + g);
            }
            *(uint4*) &sK[key][d] = kx;
            _Float16 vv[8];
            __builtin_memcpy(vv, &vx, 16);
            for (int e = 0; e < 8; ++e) sVt[d + e][key] = vv[e];
        }
        __syncthreads();
        // the scores of the wave's 16 queries against the tile's keys, in 16-key quarters, times log2(e)
        vit_float8 sc[kFaKeys / 16];
        for (int j = 0; j < kFaKeys / 16; ++j) {
            vit_float8 acc = vit_float8{0, 0, 0, 0, 0, 0, 0, 0};
            for (int s = 0; s < NT; ++s) acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa[s], fa_ld16(&sK[j * 16 + l16][s * 16]), acc);
            const bool valid = k0 + j * 16 + l16 < N;
            for (int e = 0; e < 8; ++e) sc[j][e] = valid ? acc[e] * kLog2e : -INFINITY;
        }
        // online softmax per query row: this lane holds rows 2 * e + hi of one key column per quarter; the row's other keys are in the 16 lanes of its half
        for (int e = 0; e < 8; ++e) {
            float mx = sc[0][e];
            for (int j = 1; j < kFaKeys / 16; ++j) mx = fmaxf(mx, sc[j][e]);
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 16));
            const float mnew = fmaxf(mrow[e], mx);
            const float corr = exp2f(mrow[e] - mnew);
            float sum = 0.0f;
            for (int j = 0; j < kFaKeys / 16; ++j) {
                const float pr = exp2f(sc[j][e] - mnew);
                sum += pr;
                sP[wave][2 * e + hi][j * 16 + l16] = (_Float16) pr;
            }
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 16);
            lrow[e] = lrow[e] * corr + sum;
            mrow[e] = mnew;
            for (int t = 0; t < NT; ++t) o[t][e] *= corr;
        }
        // sP is this wave's own: every lane's writes before any lane's reads, inside the wave
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
        // O += P V: A = P (row = query l16, 16 keys), B = V (16 keys, column = head dimension t * 16 + l16)
        for (int j = 0; j < kFaKeys / 16; ++j) {
            const vit_half16 pa = fa_ld16(&sP[wave][l16][j * 16]);
            for (int t = 0; t < NT; ++t) o[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, fa_ld16(&sVt[t * 16 + l16][j * 16]), o[t]);
        }
    }
    // O / row sum to the context rows: lane column = head dimension t * 16 + l16, rows 2 * e + hi
    for (int e = 0; e < 8; ++e) {
        const int qi = qw + 2 * e + hi;
        if (qi >= q0 + qc) continue;
        const float inv = 1.0f / lrow[e];
        float* out = ctx + (size_t) qi * D + hoff;
        for (int t = 0; t < NT; ++t) {
            const int d = t * 16 + l16;
            if (d < hd) out[d] = o[t][e] * inv;
        }
    }
#else
    (void) q; (void) k; (void) v; (void) ctx; (void) N; (void) q0; (void) qc; (void) D; (void) hd;
#endif
}
#endif

// x[r] += y[r] + bias
__global__ void k_add_bias_res(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ bias, int D) {
    const size_t base = (size_t) blockIdx.x * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) x[base + i] += y[base + i] + bias[i];
}

// out = gelu_tanh(y + bias) into `kind`
__global__ void k_bias_gelu_cast(const float* __restrict__ y, const float* __restrict__ bias, int n, void* out, int kind) {
    const size_t base = (size_t) blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float x = y[base + i] + bias[i];
        const float g = 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
        store_kind(out, base + i, g, kind);
    }
}

// y[r] += bias
__global__ void k_add_bias(float* __restrict__ y, const float* __restrict__ bias, int n) {
    const size_t base = (size_t) blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[base + i] += bias[i];
}

// #6470: Q8_0 block (34 bytes: IEEE fp16 scale d + 32 int8_t qs) -> 32 F16 values.
__global__ void k_dequant_q8_0_f16(const uint8_t* __restrict__ src, uint16_t* __restrict__ dst, size_t n_blocks) {
    const size_t total = n_blocks * 32;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const size_t b = idx >> 5;
        const int j = (int) (idx & 31);
        const uint8_t* p = src + b * 34;
        const uint16_t h = (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8));
        const float d = __half2float(__ushort_as_half(h));
        const int8_t q = (int8_t) p[2 + j];
        dst[idx] = f_to_f16bits(d * (float) q);
    }
}

#if !defined(STRATA_VIT_HIP)
// ---- CUDA fast-path kernels (STRATA_VIT_FULL_BATCH / STRATA_VIT_GPU_PREP / STRATA_VIT_BATCH, opt-in) ----

// Per-image patch-range & grid metadata for varlen multi-image batching.
struct BatchImgMeta {
    int patch_off;
    int pw;
    int ph;
    int nbx;
};

__device__ __forceinline__ int find_batch_img(const BatchImgMeta* __restrict__ meta, int B, int t) {
    int lo = 0, hi = B;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (meta[mid].patch_off <= t) lo = mid;
        else hi = mid;
    }
    return lo;
}

// Varlen patch post-processing: x[t] += patch bias + per-image bilinearly resized position embedding.
__global__ void k_patch_post_varlen(float* __restrict__ x, const float* __restrict__ bias, const float* __restrict__ pos, int G,
                                    const BatchImgMeta* __restrict__ meta, int B, int D) {
    const int t = blockIdx.x;
    const int bi = find_batch_img(meta, B, t);
    const BatchImgMeta im = meta[bi];
    const int lt = t - im.patch_off;
    const int b = lt / 4, r = lt % 4;
    const int ty = 2 * (b / im.nbx) + r / 2, tx = 2 * (b % im.nbx) + r % 2;
    float sfx = (float) im.pw / G, sfy = (float) im.ph / G;
    if (im.pw > 1 && G > 1) sfx = (float) (im.pw - 1) / (G - 1);
    if (im.ph > 1 && G > 1) sfy = (float) (im.ph - 1) / (G - 1);
    const float fy = (float) ty / sfy, fx = (float) tx / sfx;
    int y0 = (int) floorf(fy), x0 = (int) floorf(fx), y1 = y0 + 1, x1 = x0 + 1;
    y0 = max(0, min(y0, G - 1)); y1 = max(0, min(y1, G - 1));
    x0 = max(0, min(x0, G - 1)); x1 = max(0, min(x1, G - 1));
    const float dy = fmaxf(0.0f, fminf(fy - (float) y0, 1.0f)), dx = fmaxf(0.0f, fminf(fx - (float) x0, 1.0f));
    const float* a = pos + ((size_t) y0 * G + x0) * D;
    const float* bb = pos + ((size_t) y0 * G + x1) * D;
    const float* c = pos + ((size_t) y1 * G + x0) * D;
    const float* d = pos + ((size_t) y1 * G + x1) * D;
    float* xr = x + (size_t) t * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        xr[i] += bias[i] + (a[i] * (1 - dx) * (1 - dy) + bb[i] * dx * (1 - dy) + c[i] * (1 - dx) * dy + d[i] * dx * dy);
}

// Varlen precomputed 2D rotary cos/sin tables [N_total][hd/2] for all images in one launch.
__global__ void k_build_rope_2d_varlen(float* __restrict__ cos_out, float* __restrict__ sin_out,
                                       int N_total, const BatchImgMeta* __restrict__ meta, int B, int hd, float theta_scale) {
    const int t = blockIdx.x;
    if (t >= N_total) return;
    const int bi = find_batch_img(meta, B, t);
    const BatchImgMeta im = meta[bi];
    const int lt = t - im.patch_off;
    const int half = hd / 2, quarter = hd / 4;
    const int b = lt / 4, r = lt % 4;
    const int ty = 2 * (b / im.nbx) + r / 2, tx = 2 * (b % im.nbx) + r % 2;
    float* co = cos_out + (size_t) t * half;
    float* so = sin_out + (size_t) t * half;
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        const float freq = powf(theta_scale, (float) (j % quarter));
        float sn, cs;
        sincosf((float) (j < quarter ? ty : tx) * freq, &sn, &cs);
        co[j] = cs;
        so[j] = sn;
    }
}

// Precomputes 2D rotary cos/sin tables [N][hd/2] once per image (bit-identical to k_qkv_rope).
__global__ void k_build_rope_2d(float* __restrict__ cos_out, float* __restrict__ sin_out,
                                int N, int nbx, int hd, float theta_scale) {
    const int t = blockIdx.x;
    if (t >= N) return;
    const int half = hd / 2, quarter = hd / 4;
    const int b = t / 4, r = t % 4;
    const int ty = 2 * (b / nbx) + r / 2, tx = 2 * (b % nbx) + r % 2;
    float* co = cos_out + (size_t) t * half;
    float* so = sin_out + (size_t) t * half;
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        const float freq = powf(theta_scale, (float) (j % quarter));
        float sn, cs;
        sincosf((float) (j < quarter ? ty : tx) * freq, &sn, &cs);
        co[j] = cs;
        so[j] = sn;
    }
}

// QKV bias + precomputed 2D RoPE -> F16 q, k, v (zero powf/sincosf per layer).
__global__ void k_qkv_rope_precomp(const float* __restrict__ y, const float* __restrict__ bias,
                                   const float* __restrict__ rope_cos, const float* __restrict__ rope_sin,
                                   int row0, int heads, int hd, float qscale,
                                   uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v) {
    const int t = row0 + blockIdx.x, D = heads * hd, half = hd / 2;
    const float* yr = y + (size_t) blockIdx.x * 3 * D;
    const float* co = rope_cos + (size_t) t * half;
    const float* so = rope_sin + (size_t) t * half;
    for (int i = threadIdx.x; i < 2 * heads * half; i += blockDim.x) {
        const int part = i / (heads * half), rem = i % (heads * half), h = rem / half, j = rem % half;
        const int base = part * D + h * hd;
        const float a = yr[base + j] + bias[base + j], c = yr[base + j + half] + bias[base + j + half];
        const float cs = co[j], sn = so[j];
        uint16_t* dst = (part == 0 ? q : k) + (size_t) t * D + h * hd;
        const float sc = part == 0 ? qscale : 1.0f;
        dst[j] = f_to_f16bits((a * cs - c * sn) * sc);
        dst[j + half] = f_to_f16bits((a * sn + c * cs) * sc);
    }
    for (int e = threadIdx.x; e < D; e += blockDim.x)
        v[(size_t) t * D + e] = f_to_f16bits(yr[2 * D + e] + bias[2 * D + e]);
}

// Fused residual add + LayerNorm + 16-bit cast:
//   x[r] += y[r] + res_bias;
//   out[r] = cast_kind(LayerNorm(x[r]) * ln_w + ln_b).
__global__ void k_add_bias_res_ln_cast(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ res_bias,
                                       const float* __restrict__ ln_w, const float* __restrict__ ln_b, float eps, int D,
                                       void* out, int kind) {
    const size_t base = (size_t) blockIdx.x * D;
    float* xr = x + base;
    const float* yr = y + base;
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float val = xr[i] + (yr[i] + res_bias[i]);
        xr[i] = val;
        s += val;
    }
    const float mean = block_sum(s) / (float) D;
    float v = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = xr[i] - mean;
        v += d * d;
    }
    const float scale = rsqrtf(block_sum(v) / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        store_kind(out, base + i, (xr[i] - mean) * scale * ln_w[i] + ln_b[i], kind);
}

// Pillow-exact 22-bit fixed-point bicubic resize kernels (horizontal + vertical passes over RGB8).
constexpr int kGpuPrepPrecBits = 22;

__device__ __forceinline__ uint8_t clip_fixed_u8(int64_t acc) {
    const int64_t v = acc >> kGpuPrepPrecBits;
    return v < 0 ? (uint8_t) 0 : (v > 255 ? (uint8_t) 255 : (uint8_t) v);
}

__global__ void k_resize_x_u8(const uint8_t* __restrict__ src, int in_w, int h, uint8_t* __restrict__ dst, int out_w,
                              const int32_t* __restrict__ first, const int32_t* __restrict__ count,
                              const int32_t* __restrict__ w_taps, int stride) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (o >= out_w || y >= h) return;
    const int lo = first[o];
    const int n = count[o];
    const int32_t* k = w_taps + (size_t) o * stride;
    const uint8_t* p = src + ((size_t) y * in_w + lo) * 3;
    int64_t a0 = (int64_t) 1 << (kGpuPrepPrecBits - 1), a1 = a0, a2 = a0;
    for (int i = 0; i < n; ++i) {
        const int64_t ki = k[i];
        a0 += (int64_t) p[3 * i + 0] * ki;
        a1 += (int64_t) p[3 * i + 1] * ki;
        a2 += (int64_t) p[3 * i + 2] * ki;
    }
    uint8_t* out = dst + ((size_t) y * out_w + o) * 3;
    out[0] = clip_fixed_u8(a0);
    out[1] = clip_fixed_u8(a1);
    out[2] = clip_fixed_u8(a2);
}

__global__ void k_resize_y_u8(const uint8_t* __restrict__ src, int w, int in_h, uint8_t* __restrict__ dst, int out_h,
                              const int32_t* __restrict__ first, const int32_t* __restrict__ count,
                              const int32_t* __restrict__ w_taps, int stride) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int o = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || o >= out_h) return;
    const int lo = first[o];
    const int n = count[o];
    const int32_t* k = w_taps + (size_t) o * stride;
    const size_t rb = (size_t) w * 3;
    const uint8_t* base = src + (size_t) lo * rb + (size_t) x * 3;
    int64_t a0 = (int64_t) 1 << (kGpuPrepPrecBits - 1), a1 = a0, a2 = a0;
    for (int i = 0; i < n; ++i) {
        const int64_t ki = k[i];
        const uint8_t* p = base + (size_t) i * rb;
        a0 += (int64_t) p[0] * ki;
        a1 += (int64_t) p[1] * ki;
        a2 += (int64_t) p[2] * ki;
    }
    uint8_t* out = dst + (size_t) o * rb + (size_t) x * 3;
    out[0] = clip_fixed_u8(a0);
    out[1] = clip_fixed_u8(a1);
    out[2] = clip_fixed_u8(a2);
}

// Fused pad + normalize + 2x2 merge-order patchify directly from RGB8 [nh][nw][3] -> float32 [N][3*P*P].
__global__ void k_rgb_u8_to_patches(const uint8_t* __restrict__ rgb, int nw, int nh, int left, int top,
                                    int nbx, int P,
                                    float mean0, float mean1, float mean2,
                                    float std0, float std1, float std2,
                                    float* __restrict__ out) {
    const int t = blockIdx.x;
    const int b = t / 4, r = t % 4;
    const int py = 2 * (b / nbx) + r / 2, px = 2 * (b % nbx) + r % 2;
    const int pp = P * P, K0 = 3 * pp;
    float* dst = out + (size_t) t * K0;
    const float means[3] = {mean0, mean1, mean2};
    const float stds[3] = {std0, std1, std2};
    for (int idx = threadIdx.x; idx < K0; idx += blockDim.x) {
        const int c = idx / pp;
        const int rem = idx % pp;
        const int ky = rem / P, kx = rem % P;
        const int sy = py * P + ky - top;
        const int sx = px * P + kx - left;
        uint8_t pix = 0;
        if (sy >= 0 && sy < nh && sx >= 0 && sx < nw)
            pix = rgb[((size_t) sy * nw + sx) * 3 + c];
        dst[idx] = ((float) pix / 255.0f - means[c]) / stds[c];
    }
}

// Host-side Keys cubic taps (a = -0.5, 22-bit fixed point), using volatile double intermediates to prevent
// FMA contraction under nvcc/gcc/clang/msvc so weights match image_resize.cpp (-ffp-contract=off) bit-for-bit.
inline double exact_cubic_weight(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) {
        volatile double t = (a + 2.0) * x;
        t = t - (a + 3.0);
        t = t * x;
        t = t * x;
        return t + 1.0;
    }
    if (x < 2.0) {
        volatile double t = x - 5.0;
        t = t * x;
        t = t + 8.0;
        t = t * x;
        t = t - 4.0;
        return t * a;
    }
    return 0.0;
}

struct ExactTaps {
    int stride = 0;
    std::vector<int32_t> first;
    std::vector<int32_t> count;
    std::vector<int32_t> w;
};

ExactTaps exact_make_taps(int in_size, int out_size) {
    ExactTaps t;
    const double scale = (double) in_size / (double) out_size;
    const double filter_scale = scale < 1.0 ? 1.0 : scale;
    const double support = 2.0 * filter_scale;
    t.stride = (int) std::ceil(support) * 2 + 1;
    t.first.assign((size_t) out_size, 0);
    t.count.assign((size_t) out_size, 0);
    t.w.assign((size_t) out_size * (size_t) t.stride, 0);
    std::vector<double> real((size_t) t.stride);
    const double inv_fs = 1.0 / filter_scale;
    for (int o = 0; o < out_size; ++o) {
        const volatile double center_v = (o + 0.5) * scale;
        const double center = center_v;
        int lo = (int) (center - support + 0.5);
        if (lo < 0) lo = 0;
        int hi = (int) (center + support + 0.5);
        if (hi > in_size) hi = in_size;
        const int n = hi - lo;
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            const volatile double arg = (i + lo - center + 0.5) * inv_fs;
            const double v = exact_cubic_weight(arg);
            real[(size_t) i] = v;
            sum += v;
        }
        int32_t* dst = &t.w[(size_t) o * (size_t) t.stride];
        for (int i = 0; i < n; ++i) {
            double v = real[(size_t) i];
            if (sum != 0.0) v = v / sum;
            const volatile double scaled = v * (double) (1 << kGpuPrepPrecBits);
            dst[i] = v < 0.0 ? (int32_t) (-0.5 + scaled) : (int32_t) (0.5 + scaled);
        }
        t.first[(size_t) o] = lo;
        t.count[(size_t) o] = n;
    }
    return t;
}
#endif  // !defined(STRATA_VIT_HIP)

// ---- host side ----
uint16_t host_f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

uint16_t host_f32_to_f16(float f) {
    const __half h = __float2half_rn(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

}  // namespace

struct VitGpuImpl {
    VitGeometry g;
    int device = 0;
    cublasHandle_t blas = nullptr;
    std::vector<void*> allocs;      // every device allocation (weights and work buffers), freed in the destructor
    size_t bytes = 0, work_bytes = 0;
    std::vector<void*> work;        // the work buffers (a prefix of allocs is weights, the rest are these)
    size_t n_weight_allocs = 0;

    float *patch_w = nullptr, *patch_b = nullptr, *pos = nullptr, *post_w = nullptr, *post_b = nullptr, *mm0_b = nullptr, *mm2_b = nullptr;
    uint16_t* mm0_b16 = nullptr;      // F16 copy of mm0_b for cuBLASLt fused GELU_BIAS (allocated only when STRATA_VIT_CUBLASLT is active)
    DevW mm0, mm2;
    std::vector<DevLayer> layers;
    bool q8_expand = false;           // STRATA_VIT_Q8_EXPAND=1: opt out of compact Q8_0 weight storage (#6470)
    uint16_t* d_q8_f16 = nullptr;     // shared F16 dequant scratch for compact Q8_0 weight matrices (#6470)
    size_t q8_scratch_elems = 0;

    int cap_patches = 0;
    // Work buffers, sized for cap_patches patches N (D = width).  The GPU memory is what a reader costs next to the engine, so the matrix products run in
    // chunks of kRows tokens: only the residual stream, the attention context and the 16-bit q, k, v and GEMM input are N rows long.
    float *d_x = nullptr, *d_ctx = nullptr, *d_y = nullptr, *d_out = nullptr;   // d_x: residual [N][D]; d_ctx: attention context [N][D] (also the patch matrix, and d_out the
                                                                                 // projector's output at the end); d_y: one chunk's product [kRows][max(3D, ffn, merger)]
    uint16_t *d_a = nullptr, *d_f16 = nullptr;                    // a chunk's GEMM input in its 16-bit kind [kRows][D]; the activated FFN / merger hidden of a chunk [kRows][max(ffn, merger)]
    uint16_t *d_q16 = nullptr, *d_k16 = nullptr, *d_v16 = nullptr;   // q (scaled by 1/sqrt(head size)), k, v [N][D], F16
    uint16_t* d_S = nullptr;       // the scores of a chunk of queries for every head, F16; the softmax turns them into the probabilities in place
    size_t sp_elems = 0;
    int kRows = 512;      // rows per chunk of the matrix products (STRATA_VIT_ROWS overrides: a diagnostic)
    size_t kScoreElems = (size_t) 8 << 20;     // scores per attention chunk, 8M: 16 MB of F16 (STRATA_VIT_SCORES, in M elements, overrides)
    size_t kScoreElemsLarge = (size_t) 512 << 20;   // the chunk above 16,384 patches: 512M scores, 1 GB of F16 (see size_buffers)
    bool scores_env = false;                   // STRATA_VIT_SCORES was given: one size for every picture
    // Above 16,384 patches a score row is padded to a multiple of 64 elements and the queries of an attention chunk are a multiple of 64: with the
    // picture's own row length (limit_7000x5000.png, 65,232 patches: 514 queries per chunk, rows not 128-byte aligned) the A4000 took 108.1 s against
    // 80.3 s aligned, while 65,536 patches took 80.9 s (RESULTS-OWN-3V.md 16.2).  Up to 16,384 patches: 8 and no rounding, as before.
    // STRATA_VIT_NPAD / STRATA_VIT_QALIGN (diagnostics) set both for every picture.
    int n_pad = 0, q_align = 0;      // 0: the rule above
    int pad_for(size_t n) const { return n_pad ? n_pad : n > 16384 ? 64 : 8; }
    int align_for(size_t n) const { return q_align ? q_align : n > 16384 ? 64 : 1; }
    size_t padded(size_t n) const { const size_t p = (size_t) pad_for(n); return (n + p - 1) / p * p; }
    // BF16 matrices as F16 with F16 inputs (K_HF) on every CUDA and HIP card, Pascal and gfx1151 (Strix Halo, since 0.2.16) included.  Pascal needs one of the F16 kinds: cuBLAS has no fast BF16 kernel there (a P100 spent 645 ms of a 1,024-token picture in
    // magma_sgemmEx for BF16 against 497 ms with F16 inputs; the 12-token picture 44 ms against 15; RESULTS-OWN-3V.md 16.1).  P100, 16 pictures against the
    // float32 reference: K_HF no token under cosine 0.99 (smallest 0.9970), K_BH 44 under 0.99 (smallest 0.866), the same encode time (13.23 against 13.24 s),
    // loaded in 0.6 against 1.5 s (K_BH converts on the host).  STRATA_VIT_BF16_AS_F16 (a diagnostic) overrides: 0 = BF16 as stored (K_BF16), 1 = K_BH,
    // 2 = K_HF (vit_gpu_bf16_mode in vit_f16.h).
    int bf16_mode = BF16_TO_F16;
    struct F16Note { std::string name; Kind kind; Bf16F16Count c; long long n; };
    std::vector<F16Note> f16_notes;   // per BF16 matrix in K_HF mode: the kind it got and its counts (printed under STRATA_TRACE)

#if defined(STRATA_VIT_HIPBLASLT)
    // hipBLASLt (HIP builds that found it).  STRATA_VIT_LT=1: the 16-bit weight products; STRATA_VIT_LT_ATT=1: the two batched attention products;
    // STRATA_VIT_LT_SOL=<id>: that solution for the weight products instead of hipBLASLt's first heuristic answer; STRATA_VIT_LT_VERBOSE=1: the solution
    // of every new shape and a summary on stderr.  The solution of a shape is chosen once per process, by id or as the heuristic's first answer that fits
    // the workspace, never by timing, so two processes take the same kernels.  A shape hipBLASLt cannot run goes to hipBLAS as before.
    struct LtPlan {
        bool ok = false;
        int sol = -1;
        hipblasLtMatmulAlgo_t algo{};
        hipblasLtMatmulDesc_t op = nullptr;
        hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    };
    using LtKey = std::tuple<int, int, int, int, int, int, int, int, int, int, int, int, long long, long long, long long>;
    hipblasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = (size_t) 32 << 20;
    bool lt_weights = false, lt_att = false, lt_verbose = false;
    int lt_sol = -1;
    std::map<LtKey, LtPlan> lt_plans;
    unsigned long long lt_launches = 0, lt_fallbacks = 0;

    static hipblasLtMatrixLayout_t lt_layout(hipDataType t, int rows, int cols, int ld, int batch, long long stride) {
        hipblasLtMatrixLayout_t l = nullptr;
        if (hipblasLtMatrixLayoutCreate(&l, t, rows, cols, ld) != HIPBLAS_STATUS_SUCCESS) return nullptr;
        if (batch > 1) {
            const int32_t bc = batch;
            const int64_t st = stride;
            if (hipblasLtMatrixLayoutSetAttribute(l, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) != HIPBLAS_STATUS_SUCCESS ||
                hipblasLtMatrixLayoutSetAttribute(l, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &st, sizeof(st)) != HIPBLAS_STATUS_SUCCESS) {
                hipblasLtMatrixLayoutDestroy(l);
                return nullptr;
            }
        }
        return l;
    }
    static void lt_free(LtPlan& p) {
        if (p.op) hipblasLtMatmulDescDestroy(p.op);
        if (p.a) hipblasLtMatrixLayoutDestroy(p.a);
        if (p.b) hipblasLtMatrixLayoutDestroy(p.b);
        if (p.c) hipblasLtMatrixLayoutDestroy(p.c);
        p = LtPlan{};
    }
    // the descriptors and the solution of one call shape (made once, kept for the reader's life)
    LtPlan& lt_plan(bool ta, bool tb, int m, int n, int k, hipDataType at, int lda, long long sa, hipDataType bt, int ldb, long long sb, hipDataType ct, int ldc,
                    long long sc, int batch, int sol) {
        const LtKey key{(int) ta, (int) tb, m, n, k, (int) at, (int) bt, (int) ct, lda, ldb, ldc, batch, sa, sb, sc};
        auto it = lt_plans.find(key);
        if (it != lt_plans.end()) return it->second;
        LtPlan& p = lt_plans[key];
        const hipblasOperation_t oa = ta ? HIPBLAS_OP_T : HIPBLAS_OP_N, ob = tb ? HIPBLAS_OP_T : HIPBLAS_OP_N;
        if (hipblasLtMatmulDescCreate(&p.op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(p.op, HIPBLASLT_MATMUL_DESC_TRANSA, &oa, sizeof(oa)) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(p.op, HIPBLASLT_MATMUL_DESC_TRANSB, &ob, sizeof(ob)) != HIPBLAS_STATUS_SUCCESS ||
            !(p.a = lt_layout(at, ta ? k : m, ta ? m : k, lda, batch, sa)) || !(p.b = lt_layout(bt, tb ? n : k, tb ? k : n, ldb, batch, sb)) ||
            !(p.c = lt_layout(ct, m, n, ldc, batch, sc))) {
            lt_free(p);
            return p;
        }
        const float alpha = 1.0f, beta = 0.0f;
        size_t need = 0;
        if (sol >= 0) {      // a given solution id
            std::vector<int> ids{sol};
            std::vector<hipblasLtMatmulHeuristicResult_t> r;
            if (hipblaslt_ext::getAlgosFromIndex(lt, ids, r) == HIPBLAS_STATUS_SUCCESS && !r.empty() && r.front().state == HIPBLAS_STATUS_SUCCESS) {
                hipblasLtMatmulAlgo_t algo = r.front().algo;
                if (hipblaslt_ext::matmulIsAlgoSupported(lt, p.op, &alpha, p.a, p.b, &beta, p.c, p.c, algo, need) == HIPBLAS_STATUS_SUCCESS &&
                    need <= lt_ws_bytes) {
                    p.algo = algo;
                    p.ok = true;
                }
            }
        } else {             // hipBLASLt's first heuristic answer that fits the workspace
            hipblasLtMatmulPreference_t pref = nullptr;
            const uint64_t ws = lt_ws_bytes;
            if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)) == HIPBLAS_STATUS_SUCCESS) {
                hipblasLtMatmulHeuristicResult_t r[8];
                int got = 0;
                if (hipblasLtMatmulAlgoGetHeuristic(lt, p.op, p.a, p.b, p.c, p.c, pref, 8, r, &got) == HIPBLAS_STATUS_SUCCESS)
                    for (int i = 0; i < got && !p.ok; ++i)
                        if (r[i].state == HIPBLAS_STATUS_SUCCESS && r[i].workspaceSize <= lt_ws_bytes) {
                            p.algo = r[i].algo;
                            need = r[i].workspaceSize;
                            p.ok = true;
                        }
            }
            if (pref) hipblasLtMatmulPreferenceDestroy(pref);
        }
        if (p.ok) p.sol = hipblaslt_ext::getIndexFromAlgo(p.algo);
        if (lt_verbose)
            std::fprintf(stderr, "vit-lt: %s%s m=%d n=%d k=%d types=%d/%d/%d batch=%d -> %s %d (workspace %zu)\n", ta ? "T" : "N", tb ? "T" : "N", m, n, k, (int) at,
                         (int) bt, (int) ct, batch, p.ok ? "solution" : "hipBLAS, no solution", p.sol, need);
        if (!p.ok) { lt_free(p); p.ok = false; }
        return p;
    }
    // the product through hipBLASLt; false: not run (the caller uses hipBLAS)
    bool lt_mm(bool ta, bool tb, int m, int n, int k, const void* A, cudaDataType_t at, int lda, long long sa, const void* B, cudaDataType_t bt, int ldb,
               long long sb, void* C, cudaDataType_t ct, int ldc, long long sc, int batch, int sol) {
        LtPlan& p = lt_plan(ta, tb, m, n, k, at, lda, sa, bt, ldb, sb, ct, ldc, sc, batch, sol);
        if (!p.ok) { ++lt_fallbacks; return false; }
        const float alpha = 1.0f, beta = 0.0f;
        if (hipblasLtMatmul(lt, p.op, &alpha, A, p.a, B, p.b, &beta, C, p.c, C, p.c, &p.algo, lt_ws, lt_ws_bytes, nullptr) != HIPBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "vit-lt: the hipBLASLt product failed (m=%d n=%d k=%d batch=%d); hipBLAS from now on for this shape\n", m, n, k, batch);
            lt_free(p);
            p.ok = false;
            ++lt_fallbacks;
            return false;
        }
        ++lt_launches;
        return true;
    }
    void lt_setup() {
        auto on = [](const char* name) { const char* e = std::getenv(name); return e && std::atoi(e) != 0; };
        lt_weights = on("STRATA_VIT_LT");
        lt_att = on("STRATA_VIT_LT_ATT");
        lt_verbose = on("STRATA_VIT_LT_VERBOSE");
        if (const char* e = std::getenv("STRATA_VIT_LT_SOL")) lt_sol = std::atoi(e);
        if (!lt_weights && !lt_att) return;
        if (hipblasLtCreate(&lt) != HIPBLAS_STATUS_SUCCESS || cudaMalloc(&lt_ws, lt_ws_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "vit-lt: hipBLASLt is not usable here; hipBLAS for every product\n");
            if (lt) { hipblasLtDestroy(lt); lt = nullptr; }
            lt_ws = nullptr;
            lt_weights = lt_att = false;
            return;
        }
        std::fprintf(stderr, "vit-lt: hipBLASLt for %s%s%s (solution %s)\n", lt_weights ? "the weight products" : "", lt_weights && lt_att ? " and " : "",
                     lt_att ? "the attention products" : "", lt_sol >= 0 ? std::to_string(lt_sol).c_str() : "heuristic");
    }
    void lt_close() {
        for (auto& kv : lt_plans) lt_free(kv.second);
        lt_plans.clear();
        if (lt_ws) (void) cudaFree(lt_ws);
        if (lt) hipblasLtDestroy(lt);
        if (lt_verbose && (lt_launches || lt_fallbacks))
            std::fprintf(stderr, "vit-lt: %llu hipBLASLt products, %llu by hipBLAS\n", lt_launches, lt_fallbacks);
        lt = nullptr;
        lt_ws = nullptr;
    }
#endif

#if defined(STRATA_VIT_HIP)
    // STRATA_VIT_HPA16=1 (on by default on gfx1151 only, see VitGpu::load): the 16-bit weight products ask rocBLAS for a 16-bit RESULT with float32 accumulation (BF16 -> BF16 and F16 -> F16,
    // compute 32F: rocBLAS's BB_HPA / HH_HPA kernels), then widen it to float32.  On gfx110x and gfx1151 the Windows ROCm package's rocBLAS has tuned kernels
    // for those types and only its generic fallback kernels for BF16 / F16 -> F32 (BS_HPA / HS_HPA), which our products asked for (lane COVER 11-11,
    // phaseA-tests\par\RESULTS-COVER.md); mtmd's reader asks for the 16-bit result there.  STRATA_VIT_HPA16_ATT=1: the same for the attention's P*V product
    // (F16 -> F16, float32 accumulation; the score product S is F16 -> F16 already).  The result is the float32 sum rounded once to 16 bits.
    bool hpa16 = false, hpa16_att = false;
    // [DRAFT, status: research] STRATA_VIT_FA (on by default on gfx1151 only, see VitGpu::load; =1 asks for it on another gfx11 card, =0 turns it off): the fused attention
    // k_attn_fa_gfx11 on gfx11 cards (wave32).  A launch takes at most fa_units query x key x head
    // triples (STRATA_VIT_FA_UNITS overrides): 2^29, measured on the 780M with the first version at about 1.4 TFLOP/s as about 110 ms, so far
    // from the Windows GPU timeout of 2 s on any gfx11 card, also at the 16,384-token limit (65,232 patches: about 130 launches a layer).  With STRATA_VIT_PROF the longest launch of an encode is printed.
    bool fa = false;
    long long fa_units = 1LL << 29;
    double fa_longest_ms = 0.0;
    uint16_t *d_y16 = nullptr, *d_pv16 = nullptr;     // the 16-bit results (sized with the work buffers when the switch is on)
    size_t y16_elems = 0, pv16_elems = 0;
#endif
#if !defined(STRATA_VIT_HIP)
    // Opt-in CUDA fast-path switches (default false unless STRATA_VISION_FAST=1 or explicit env var).
    bool cuda_fa = false;       // STRATA_VIT_CUDA_FA: Tensor Core FlashAttention (vit_gpu_fa.cuh, sm_75+)
    bool fa_f16acc = false;     // STRATA_VIT_FA_F16ACC: 2x GeForce rate FP16 per-tile MMA accum in FlashAttention (sm_80+)
    bool full_batch = false;    // STRATA_VIT_FULL_BATCH: arena aliasing + large R + precomp 2D RoPE + fused res/LN + pinned staging
    bool gpu_prep = false;      // STRATA_VIT_GPU_PREP: GPU-side Pillow-exact bicubic resize + normalize + 2x2 patchify
    bool use_cublaslt = false;  // STRATA_VIT_CUBLASLT: cuBLASLt fused GELU_BIAS (F16 out) for ffn_up & mm0 + 32 MiB workspace
    bool gemm_f16acc = false;   // STRATA_VIT_GEMM_F16ACC: opt-in CUBLAS_COMPUTE_16F (default OFF even under STRATA_VISION_FAST=1)
    bool batch_on = false;      // STRATA_VIT_BATCH: true varlen multi-image batching
    int batch_max_patches = 8192;  // STRATA_VIT_BATCH_MAX_PATCHES: micro-batch cap (keeps VRAM <= 1,090 MiB)
    bool batch_max_patches_env = false;
    bool rows_env = false;      // STRATA_VIT_ROWS was explicitly set
    long long cuda_fa_units = 1LL << 31;  // max query * key * head triples per FlashAttention launch (single launch for N <= 11500)
    float *d_rope_cos = nullptr, *d_rope_sin = nullptr;  // precomputed 2D RoPE [N][HD/2]
    void* d_arena = nullptr;
    size_t arena_bytes = 0;
    void* d_prep_buf = nullptr;           // fallback GPU prep scratch when !full_batch or huge source image
    size_t prep_buf_bytes = 0;
    void* d_batch_aux = nullptr;          // tiny reusable device buffer for BatchImgMeta + FaBlockDesc (< 32 KB)
    size_t batch_aux_bytes = 0;
    uint8_t* h_pin_u8 = nullptr;          // reusable pinned host buffer for uint8 H2D
    size_t h_pin_u8_bytes = 0;
    float* h_pin_f32 = nullptr;           // reusable pinned host buffer for FP32 H2D/D2H
    size_t h_pin_f32_elems = 0;

    // cuBLAS / cuBLASLt shared 32 MiB workspace and cached fused GELU_BIAS plans.
    struct CudaLtPlan {
        bool ok = false;
        cublasLtMatmulAlgo_t algo{};
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
    };
    using CudaLtKey = std::tuple<int, int, int, int, int>;  // (m, n, k, in_dtype, f16_acc)
    cublasLtHandle_t cuda_lt = nullptr;
    void* cuda_lt_ws = nullptr;
    size_t cuda_lt_ws_bytes = (size_t) 32 << 20;
    std::map<CudaLtKey, CudaLtPlan> cuda_lt_plans;
    uint16_t* d_y16_cuda = nullptr;       // allocated only when STRATA_VIT_GEMM_F16ACC=1
    size_t y16_cuda_elems = 0;

    static void cuda_lt_free_plan(CudaLtPlan& p) {
        if (p.op) cublasLtMatmulDescDestroy(p.op);
        if (p.a) cublasLtMatrixLayoutDestroy(p.a);
        if (p.b) cublasLtMatrixLayoutDestroy(p.b);
        if (p.d) cublasLtMatrixLayoutDestroy(p.d);
        p = CudaLtPlan{};
    }

    void cuda_lt_close() {
        for (auto& kv : cuda_lt_plans) cuda_lt_free_plan(kv.second);
        cuda_lt_plans.clear();
        if (cuda_lt_ws) {
            (void) cudaFree(cuda_lt_ws);
            bytes -= cuda_lt_ws_bytes;
            cuda_lt_ws = nullptr;
        }
        if (cuda_lt) { cublasLtDestroy(cuda_lt); cuda_lt = nullptr; }
    }

    void cuda_lt_setup() {
        if (!full_batch && !use_cublaslt && !gemm_f16acc) return;
        if (cudaMalloc(&cuda_lt_ws, cuda_lt_ws_bytes) == cudaSuccess) {
            bytes += cuda_lt_ws_bytes;
            (void) cublasSetWorkspace(blas, cuda_lt_ws, cuda_lt_ws_bytes);
        } else {
            (void) cudaGetLastError();
            cuda_lt_ws = nullptr;
        }
        if (use_cublaslt) {
            if (!cuda_lt_ws || cublasLtCreate(&cuda_lt) != CUBLAS_STATUS_SUCCESS) {
                if (cuda_lt) { cublasLtDestroy(cuda_lt); cuda_lt = nullptr; }
                use_cublaslt = false;
            }
        }
    }

    CudaLtPlan& cuda_lt_gelu_plan(int m, int n, int k, cudaDataType_t in_t, const void* sample_bias, bool f16_acc) {
        const CudaLtKey key{m, n, k, (int) in_t, f16_acc ? 1 : 0};
        auto it = cuda_lt_plans.find(key);
        if (it != cuda_lt_plans.end()) return it->second;
        CudaLtPlan& p = cuda_lt_plans[key];
        const cublasOperation_t oa = CUBLAS_OP_T, ob = CUBLAS_OP_N;
        const cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_GELU_BIAS;
        const cublasComputeType_t ctype = f16_acc ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F;
        const cudaDataType_t stype = f16_acc ? CUDA_R_16F : CUDA_R_32F;
        if (cublasLtMatmulDescCreate(&p.op, ctype, stype) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &oa, sizeof(oa)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &ob, sizeof(ob)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &sample_bias, sizeof(sample_bias)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&p.a, in_t, k, m, k) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&p.b, in_t, k, n, k) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&p.d, CUDA_R_16F, m, n, m) != CUBLAS_STATUS_SUCCESS) {
            cuda_lt_free_plan(p);
            return p;
        }
        cublasLtMatmulPreference_t pref = nullptr;
        const size_t ws = cuda_lt_ws_bytes;
        if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)) == CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulHeuristicResult_t r[8];
            int got = 0;
            if (cublasLtMatmulAlgoGetHeuristic(cuda_lt, p.op, p.a, p.b, p.d, p.d, pref, 8, r, &got) == CUBLAS_STATUS_SUCCESS) {
                for (int i = 0; i < got && !p.ok; ++i) {
                    if (r[i].state == CUBLAS_STATUS_SUCCESS && r[i].workspaceSize <= cuda_lt_ws_bytes) {
                        p.algo = r[i].algo;
                        p.ok = true;
                    }
                }
            }
        }
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (!p.ok) cuda_lt_free_plan(p);
        return p;
    }

    // Fused y16[M][w.rows] = gelu_tanh(A[M][w.cols] * w^T + bias16), outputting F16 directly via cuBLASLt.
    // Returns: 1 = ran via cuBLASLt, 0 = fallback to standard GEMM + k_bias_gelu_cast, -1 = hard error (err set).
    int lt_gemm_gelu_bias(const DevW& w, const void* A, int M, const uint16_t* bias16, uint16_t* out16, std::string& err, bool skip_q8_dequant = false) {
        if (!use_cublaslt || !cuda_lt || !cuda_lt_ws || !bias16 || round_out) return 0;
        const cudaDataType_t in_t = dtype(w.kind);
        if (in_t != CUDA_R_16F) return 0;
        const void* wp = w.p;
        if (w.is_q8) {
            if (!skip_q8_dequant && !dequant_q8(w, err)) return -1;
            wp = d_q8_f16;
        }
        CudaLtPlan& p = cuda_lt_gelu_plan(w.rows, M, w.cols, in_t, bias16, gemm_f16acc);
        if (!p.ok) return 0;
        const void* bptr = bias16;
        if (cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bptr, sizeof(bptr)) != CUBLAS_STATUS_SUCCESS) {
            cuda_lt_free_plan(p);
            return 0;
        }
        cublasStatus_t s;
        if (gemm_f16acc) {
            const __half ah = __float2half_rn(1.0f), bh = __float2half_rn(0.0f);
            s = cublasLtMatmul(cuda_lt, p.op, &ah, wp, p.a, A, p.b, &bh, out16, p.d, out16, p.d, &p.algo, cuda_lt_ws, cuda_lt_ws_bytes, nullptr);
        } else {
            const float af = 1.0f, bf = 0.0f;
            s = cublasLtMatmul(cuda_lt, p.op, &af, wp, p.a, A, p.b, &bf, out16, p.d, out16, p.d, &p.algo, cuda_lt_ws, cuda_lt_ws_bytes, nullptr);
        }
        if (s != CUBLAS_STATUS_SUCCESS) {
            cuda_lt_free_plan(p);
            return 0;
        }
        return 1;
    }

    static size_t align256(size_t x) { return (x + 255) & ~(size_t) 255; }

    bool ensure_prep_buf(size_t need, std::string& err) {
        if (need <= prep_buf_bytes) return true;
        if (d_prep_buf) {
            (void) cudaFree(d_prep_buf);
            bytes -= prep_buf_bytes;
            d_prep_buf = nullptr;
            prep_buf_bytes = 0;
        }
        void* q = nullptr;
        const cudaError_t e = cudaMalloc(&q, need);
        if (e != cudaSuccess) { err = std::string("GPU memory (prep): ") + cudaGetErrorString(e); (void) cudaGetLastError(); return false; }
        d_prep_buf = q;
        prep_buf_bytes = need;
        bytes += need;
        return true;
    }

    bool ensure_batch_aux(size_t need, std::string& err) {
        if (need <= batch_aux_bytes) return true;
        if (d_batch_aux) {
            (void) cudaFree(d_batch_aux);
            bytes -= batch_aux_bytes;
            d_batch_aux = nullptr;
            batch_aux_bytes = 0;
        }
        void* q = nullptr;
        const cudaError_t e = cudaMalloc(&q, need);
        if (e != cudaSuccess) { err = std::string("GPU memory (batch): ") + cudaGetErrorString(e); (void) cudaGetLastError(); return false; }
        d_batch_aux = q;
        batch_aux_bytes = need;
        bytes += need;
        return true;
    }

    bool ensure_pin_u8(size_t need) {
        if (need <= h_pin_u8_bytes) return true;
        if (h_pin_u8) { (void) cudaFreeHost(h_pin_u8); h_pin_u8 = nullptr; h_pin_u8_bytes = 0; }
        void* p = nullptr;
        if (cudaHostAlloc(&p, need, cudaHostAllocDefault) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        h_pin_u8 = (uint8_t*) p;
        h_pin_u8_bytes = need;
        return true;
    }

    bool ensure_pin_f32(size_t elems) {
        if (elems <= h_pin_f32_elems) return true;
        if (h_pin_f32) { (void) cudaFreeHost(h_pin_f32); h_pin_f32 = nullptr; h_pin_f32_elems = 0; }
        void* p = nullptr;
        if (cudaHostAlloc(&p, elems * sizeof(float), cudaHostAllocDefault) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        h_pin_f32 = (float*) p;
        h_pin_f32_elems = elems;
        return true;
    }
#endif

    // C = alpha * op(A) * op(B), batched, column-major as the BLAS wants it
    bool bgemm(bool ta, bool tb, int m, int n, int k, const void* A, cudaDataType_t at, int lda, long long sa, const void* B, cudaDataType_t bt, int ldb,
               long long sb, void* C, cudaDataType_t ct, int ldc, long long sc, int batch, std::string& err) {
#if defined(STRATA_VIT_HIPBLASLT)
        if (lt_att && lt_mm(ta, tb, m, n, k, A, at, lda, sa, B, bt, ldb, sb, C, ct, ldc, sc, batch, -1)) return true;
#endif
#if defined(STRATA_VIT_HIP)
        // a float32 result whose batches tile its rows (P*V: the heads side by side in a row of the context): 16-bit result, then widened
        if (hpa16_att && ct == CUDA_R_32F && at == CUDA_R_16F && bt == CUDA_R_16F && (long long) batch * sc == ldc && m <= ldc &&
            (size_t) n * ldc <= pv16_elems) {
            const float alpha = 1.0f, beta = 0.0f;
            const cublasStatus_t s = cublasGemmStridedBatchedEx(blas, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, &alpha, A, at, lda,
                                                                sa, B, bt, ldb, sb, &beta, d_pv16, CUDA_R_16F, ldc, sc, batch, VIT_COMPUTE_32F, VIT_GEMM_DEFAULT);
            if (s != CUBLAS_STATUS_SUCCESS) { err = "the batched BLAS product failed (status " + std::to_string((int) s) + ")"; return false; }
            const size_t cnt = (size_t) n * ldc;
            k_widen16<<<blocks_for(cnt), 256>>>(d_pv16, cnt, (float*) C, (int) K_F16);
            return true;
        }
#endif
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t s = cublasGemmStridedBatchedEx(blas, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, &alpha, A, at, lda, sa,
                                                            B, bt, ldb, sb, &beta, C, ct, ldc, sc, batch, VIT_COMPUTE_32F, VIT_GEMM_DEFAULT);
        if (s != CUBLAS_STATUS_SUCCESS) { err = "the batched BLAS product failed (status " + std::to_string((int) s) + ")"; return false; }
        return true;
    }

    ~VitGpuImpl() {
        (void) cudaSetDevice(device);
#if defined(STRATA_VIT_HIPBLASLT)
        lt_close();
#endif
#if !defined(STRATA_VIT_HIP)
        cuda_lt_close();
        if (d_prep_buf) (void) cudaFree(d_prep_buf);
        if (d_batch_aux) (void) cudaFree(d_batch_aux);
        if (h_pin_u8) (void) cudaFreeHost(h_pin_u8);
        if (h_pin_f32) (void) cudaFreeHost(h_pin_f32);
#endif
        for (void* p : allocs) (void) cudaFree(p);
        if (blas) cublasDestroy(blas);
    }
    template <class T> bool alloc(T*& p, size_t n, std::string& err, bool weight) {
        void* q = nullptr;
        const cudaError_t e = cudaMalloc(&q, n * sizeof(T));
        if (e != cudaSuccess) { err = std::string("GPU memory: ") + cudaGetErrorString(e); (void) cudaGetLastError(); return false; }
        p = (T*) q;
        allocs.push_back(q);
        bytes += n * sizeof(T);
        if (!weight) work_bytes += n * sizeof(T);
        return true;
    }
    bool upload_f32(float*& dst, const Gguf& gg, const std::string& name, std::string& err, uint16_t** dst_f16 = nullptr) {
        const GgufTensorInfo* t = gg.tensor(name);
        if (!t) { err = "the mmproj file lacks the tensor " + name; return false; }
        std::vector<float> h((size_t) t->nelem());
        if (!gg.read_f32(*t, h.data(), err)) return false;
        if (!alloc(dst, h.size(), err, true)) return false;
        if (cudaMemcpy(dst, h.data(), h.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
        if (dst_f16) {
            std::vector<uint16_t> h16(h.size());
            for (size_t i = 0; i < h.size(); ++i) h16[i] = host_f32_to_f16(h[i]);
            if (!alloc(*dst_f16, h16.size(), err, true)) return false;
            if (cudaMemcpy(*dst_f16, h16.data(), h16.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
        }
        return true;
    }
    bool upload_matrix(DevW& w, const Gguf& gg, const std::string& name, std::string& err) {
        const GgufTensorInfo* t = gg.tensor(name);
        if (!t || t->ne.size() != 2) { err = "the mmproj file lacks the matrix " + name; return false; }
        w.cols = (int) t->ne[0];
        w.rows = (int) t->ne[1];
        const size_t n = (size_t) t->nelem();
        std::vector<unsigned char> raw;
        if (t->type == GT_BF16 && bf16_mode == BF16_TO_F16) {    // BF16 -> F16 (K_HF) unless a weight is beyond F16's range
            raw.resize(n * 2);
            if (!gg.read_raw(*t, raw.data(), err)) return false;
            // the full count (weights not exact in F16, their largest error) only for the trace; the rule needs the overflow count alone
            Bf16F16Count c;
            if (trace) c = bf16_count_f16((const uint16_t*) raw.data(), (long long) n);
            else c.overflow = bf16_count_beyond_f16((const uint16_t*) raw.data(), (long long) n);
            w.kind = bf16_matrix_fits_f16(c.overflow) ? K_HF : K_BF16;
            f16_notes.push_back({name, w.kind, c, (long long) n});
            // uploaded as stored and turned into F16 on the GPU (k_bf16_to_f16): a host loop over the 444 M weights of the Qwen3.8 reader took 0.8 s
        } else if (t->type == GT_BF16 && bf16_mode == BF16_ROUNDED) {   // BF16 -> F16 (K_BH)
            std::vector<float> f(n);
            if (!gg.read_f32(*t, f.data(), err)) return false;
            raw.resize(n * 2);
            w.kind = K_BH;
            for (size_t i = 0; i < n; ++i) {
                const uint16_t u = host_f32_to_f16(f[i]);
                std::memcpy(&raw[i * 2], &u, 2);
            }
        } else if (t->type == GT_F16 || t->type == GT_BF16) {   // as stored
            raw.resize(n * 2);
            if (!gg.read_raw(*t, raw.data(), err)) return false;
            w.kind = t->type == GT_F16 ? K_F16 : K_BF16;
        } else if (t->type == GT_Q8_0 && !q8_expand && (n % 32 == 0) && t->nbytes == (n / 32) * 34) {
            // #6470: keep Q8_0 matrices compact in VRAM (~1.06 B/elem instead of 2 B/elem F16) and dequantize into d_q8_f16 before GEMM.
            raw.resize((size_t) t->nbytes);
            if (!gg.read_raw(*t, raw.data(), err)) return false;
            w.kind = K_F16;
            w.is_q8 = true;
            uint8_t* dev = nullptr;
            if (!alloc(dev, raw.size(), err, true)) return false;
            w.p = dev;
            if (cudaMemcpy(w.p, raw.data(), raw.size(), cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
            if (n > q8_scratch_elems) q8_scratch_elems = n;
            return true;
        } else {                                                 // F32 -> BF16, Q8_0 (when expanded) -> F16
            std::vector<float> f(n);
            if (!gg.read_f32(*t, f.data(), err)) return false;
            raw.resize(n * 2);
            const bool bf = t->type == GT_F32;
            w.kind = bf ? K_BF16 : K_F16;
            for (size_t i = 0; i < n; ++i) {
                const uint16_t u = bf ? host_f32_to_bf16(f[i]) : host_f32_to_f16(f[i]);
                std::memcpy(&raw[i * 2], &u, 2);
            }
        }
        uint16_t* dev = nullptr;
        if (!alloc(dev, n, err, true)) return false;
        w.p = dev;
        if (cudaMemcpy(w.p, raw.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
        if (w.kind == K_HF) {
            k_bf16_to_f16<<<blocks_for(n), 256>>>(dev, n);
            if (cudaGetLastError() != cudaSuccess) { err = "the BF16 to F16 conversion failed on the GPU"; return false; }
        }
        return true;
    }
    bool trace = false;               // STRATA_TRACE: the per-matrix F16 counts
    static cudaDataType_t dtype(Kind k) { return k == K_F32 ? CUDA_R_32F : (k == K_F16 || k == K_BH || k == K_HF) ? CUDA_R_16F : CUDA_R_16BF; }

    bool dequant_q8(const DevW& w, std::string& err) {
        if (!w.is_q8) return true;
        const size_t n = (size_t) w.rows * (size_t) w.cols;
        k_dequant_q8_0_f16<<<blocks_for(n), 256>>>((const uint8_t*) w.p, d_q8_f16, n / 32);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { err = std::string("the Q8_0 weight dequantization failed: ") + cudaGetErrorString(e); return false; }
        return true;
    }

    // y[M][N] (float32) = A[M][K] (kind of w) * w^T
    bool gemm(const DevW& w, const void* A, int M, void* y, cudaDataType_t kind_a, std::string& err, bool skip_q8_dequant = false) {
        const float alpha = 1.0f, beta = 0.0f;
        const void* wp = w.p;
        if (w.is_q8) {
            if (!skip_q8_dequant && !dequant_q8(w, err)) return false;
            wp = d_q8_f16;
        }
        bool done = false;
#if defined(STRATA_VIT_HIPBLASLT)
        if (lt_weights && kind_a != CUDA_R_32F)
            done = lt_mm(true, false, w.rows, M, w.cols, wp, kind_a, w.cols, 0, A, kind_a, w.cols, 0, y, CUDA_R_32F, w.rows, 0, 1, lt_sol);
#endif
#if defined(STRATA_VIT_HIP)
        if (!done && hpa16 && kind_a != CUDA_R_32F && (size_t) M * w.rows <= y16_elems) {
            const cublasStatus_t s = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, M, w.cols, &alpha, wp, kind_a, w.cols, A, kind_a, w.cols, &beta, d_y16,
                                                  kind_a, w.rows, VIT_COMPUTE_32F, VIT_GEMM_DEFAULT);
            if (s != CUBLAS_STATUS_SUCCESS) { err = "the BLAS matrix product failed (status " + std::to_string((int) s) + ")"; return false; }
            const size_t cnt = (size_t) M * w.rows;
            k_widen16<<<blocks_for(cnt), 256>>>(d_y16, cnt, (float*) y, kind_a == CUDA_R_16F ? (int) K_F16 : (int) K_BF16);
            done = true;
        }
#endif
#if !defined(STRATA_VIT_HIP)
        if (!done && gemm_f16acc && kind_a == CUDA_R_16F && (size_t) M * w.rows <= y16_cuda_elems) {
            const __half ah = __float2half_rn(1.0f), bh = __float2half_rn(0.0f);
            const cublasStatus_t s = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, M, w.cols, &ah, wp, CUDA_R_16F, w.cols, A, CUDA_R_16F, w.cols, &bh,
                                                  d_y16_cuda, CUDA_R_16F, w.rows, CUBLAS_COMPUTE_16F, VIT_GEMM_DEFAULT);
            if (s != CUBLAS_STATUS_SUCCESS) { err = "the BLAS matrix product (F16 acc) failed (status " + std::to_string((int) s) + ")"; return false; }
            const size_t cnt = (size_t) M * w.rows;
            k_widen16<<<blocks_for(cnt), 256>>>(d_y16_cuda, cnt, (float*) y, (int) K_F16);
            done = true;
        }
#endif
        if (!done) {
            const cublasStatus_t s = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, M, w.cols, &alpha, wp, kind_a, w.cols, A, kind_a, w.cols, &beta, y,
                                                  CUDA_R_32F, w.rows, VIT_COMPUTE_32F, VIT_GEMM_DEFAULT);
            if (s != CUBLAS_STATUS_SUCCESS) { err = "the BLAS matrix product failed (status " + std::to_string((int) s) + ")"; return false; }
        }
        if (round_out && w.kind != K_F32) {   // the result as ggml's GPU path keeps it: 16 bits (its inputs are 16 bits here already)
            const size_t n = (size_t) M * w.rows;
            k_round<<<blocks_for(n), 256>>>((float*) y, n, (int) w.kind);
        }
        return true;
    }
    bool round_out = false;           // STRATA_VIT_REF_ROUND=1 (a diagnostic, off by default): round every matrix product's result to its weight's 16-bit type
    static int blocks_for(size_t n, int per = 256) { return (int) std::min<size_t>((n + per - 1) / per, 65535); }

    bool size_buffers(int patches, std::string& err) {
        if (patches <= cap_patches) return true;
        (void) cudaSetDevice(device);
        // free the old work buffers and take new ones sized for this many patches
        for (size_t i = allocs.size(); i > n_weight_allocs; --i) { (void) cudaFree(allocs[i - 1]); }
        bytes -= work_bytes;
        work_bytes = 0;
        allocs.resize(n_weight_allocs);
        const size_t N = (size_t) patches, D = (size_t) g.width, F = (size_t) std::max(g.ffn, g.merger_hidden);
        const size_t K0 = (size_t) 3 * g.patch * g.patch;
        d_x = d_y = d_ctx = d_out = nullptr;
        d_a = d_f16 = d_q16 = d_k16 = d_v16 = nullptr;
        d_S = nullptr;
#if !defined(STRATA_VIT_HIP)
        d_rope_cos = d_rope_sin = nullptr;
        d_arena = nullptr;
        arena_bytes = 0;
        d_y16_cuda = nullptr;
        y16_cuda_elems = 0;
        if (full_batch) {
            // Arena-aliased work buffers (STRATA_VIT_FULL_BATCH):
            //   Persistent: d_x [N][D], d_rope_cos [N][HD/2], d_rope_sin [N][HD/2] (+ 32 MiB shared cuBLAS/cuBLASLt workspace).
            //   With cuBLASLt fused GELU_BIAS (F16 out) + single-chunk d_a_qkv aliasing d_v16:
            //     At N=8192 (1920x1080): Phase 1 = 162 MiB, Phase 4 = 103.25 MiB, Phase 5 = 90 MiB -> arena = 162 MiB!
            //     Total device_bytes() at N=8192 = ~857 (weights) + 38.25 + 32 (ws) + 162 (arena) = ~1,089 MiB (<= 1,100 MiB)
            //     with 100% single-chunk full batch across QKV, Attention, O-proj, FFN, and Merger!
            const size_t HD2 = (size_t) (g.head_dim / 2);
            const size_t F_ffn = (size_t) g.ffn;
            const size_t R_qkv_size = rows_env ? std::min<size_t>(N, (size_t) kRows) : std::min<size_t>(N, (size_t) 8192);
            const size_t R_ffn_size = rows_env ? std::min<size_t>(N, (size_t) kRows) : std::min<size_t>(N, (size_t) (use_cublaslt ? 8192 : 6144));
            const size_t qkv16_one = align256(N * D * 2);
            const size_t off_after_qkv16 = std::max(3 * qkv16_one, align256(N * D * 4));
            const size_t off_ctx = std::max(off_after_qkv16, align256(N * D * 2) + align256(N * D * 4));
            const size_t ctx_elems = std::max({N * D, N * K0, (N / 4) * (size_t) g.out_dim});
            const size_t phase0 = align256(N * K0 * 4);
            // When R_qkv_size == N (single chunk), d_a_qkv aliases d_v16 (dead during QKV GEMM) -> saves N*D*2 (18 MiB at N=8192)!
            const size_t phase1 = (R_qkv_size == N)
                                      ? (off_after_qkv16 + align256(N * 3 * D * 4))
                                      : (off_after_qkv16 + align256(R_qkv_size * D * 2) + align256(R_qkv_size * 3 * D * 4));
            const size_t phase2_no_s = off_ctx + align256(ctx_elems * 4);
            size_t phase2 = phase2_no_s;
            const size_t Np = padded(N);
            const size_t budget = (N > 16384 && !scores_env) ? kScoreElemsLarge : kScoreElems;
            if (!cuda_fa) {
                sp_elems = std::min<size_t>((size_t) g.heads * N * Np, std::max<size_t>(budget, (size_t) g.heads * Np * 64));
                phase2 = phase2_no_s + align256(sp_elems * 2);
            } else {
                sp_elems = 0;
            }
            const size_t phase4 = use_cublaslt
                                      ? (std::max(align256(R_ffn_size * D * 4), align256(R_ffn_size * D * 2)) + align256(R_ffn_size * F_ffn * 2))
                                      : (std::max(align256(R_ffn_size * D * 4), align256(R_ffn_size * D * 2) + align256(R_ffn_size * F_ffn * 4)) +
                                         align256(R_ffn_size * F_ffn * 2));
            const size_t M_cap = std::max<size_t>(1, N / 4);
            const size_t RM_size = rows_env ? std::max<size_t>(1, std::min<size_t>(M_cap, R_qkv_size / 4)) : std::min<size_t>(M_cap, (size_t) 2048);
            const size_t off_mm = std::max(off_after_qkv16, align256(M_cap * (size_t) g.out_dim * 4));
            const size_t phase5 = use_cublaslt
                                      ? (off_mm + align256(RM_size * 4 * D * 2) + align256(RM_size * (size_t) g.merger_hidden * 2))
                                      : (off_mm + align256(RM_size * 4 * D * 2) + align256(RM_size * (size_t) g.merger_hidden * 4) +
                                         align256(RM_size * (size_t) g.merger_hidden * 2));
            size_t need_arena = std::max({phase0, phase1, phase2, phase4, phase5});
            uint8_t* arena_ptr = nullptr;
            bool ok = alloc(d_x, N * D, err, false) && alloc(d_rope_cos, N * HD2, err, false) && alloc(d_rope_sin, N * HD2, err, false);
            if (ok && !alloc(arena_ptr, need_arena, err, false)) {
                ok = false;
                if (!cuda_fa && budget != kScoreElems) {
                    err.clear();
                    sp_elems = std::min<size_t>((size_t) g.heads * N * Np, std::max<size_t>(kScoreElems, (size_t) g.heads * Np * 64));
                    phase2 = phase2_no_s + align256(sp_elems * 2);
                    need_arena = std::max({phase0, phase1, phase2, phase4, phase5});
                    ok = alloc(arena_ptr, need_arena, err, false);
                }
            }
            if (ok && gemm_f16acc) {
                y16_cuda_elems = std::max({R_qkv_size * 3 * D, R_ffn_size * F_ffn, M_cap * (size_t) g.out_dim});
                ok = alloc(d_y16_cuda, y16_cuda_elems, err, false);
            }
            if (!ok) { cap_patches = 0; return false; }
            d_arena = arena_ptr;
            arena_bytes = need_arena;
            d_out = (float*) d_arena;
            cap_patches = patches;
            return true;
        }
#endif
        // attention by batched GEMMs: scores S (float32) and probabilities P (F16) of a chunk of queries for every head, at most kScoreElems each
        // (a very large picture gets at least 64 queries per chunk, so its many chunks stay few)
        // a score row is padded to a multiple of 8 elements (the product's leading dimension): with an odd row length the BLAS cannot use its tensor-core
        // kernels (a 93-token picture spent half its time there)
        const size_t Np = padded(N);
        // above 16,384 patches (pictures of more than 4,096 tokens) the chunk is 512M scores (1 GB): with the 16 MB chunk such a picture runs 64 queries per
        // product and the attention is launch-bound (l620, 16,384 tokens: 33.4 s, 1.17 of mtmd-GPU; with 512M 24.8 s, 0.87, at 3,398 MiB against mtmd-GPU's
        // 3,858; RESULTS-OWN-3V.md 12.11).  STRATA_VIT_SCORES sets both sizes.
        const size_t budget = (N > 16384 && !scores_env) ? kScoreElemsLarge : kScoreElems;
        sp_elems = std::min<size_t>((size_t) g.heads * N * Np, std::max<size_t>(budget, (size_t) g.heads * Np * 64));
        const size_t R = std::min<size_t>(N, (size_t) kRows);
        // d_ctx holds, one after the other: the patch matrix, the attention context, and at the end the projector's output rows (d_out)
        const size_t ctx_elems = std::max({N * D, N * K0, (N / 4) * (size_t) g.out_dim});
        bool ok = alloc(d_x, N * D, err, false) && alloc(d_ctx, ctx_elems, err, false) && alloc(d_y, R * std::max<size_t>(3 * D, F), err, false) &&
                  alloc(d_a, R * D, err, false) && alloc(d_f16, R * F, err, false) &&
                  alloc(d_q16, N * D, err, false) && alloc(d_k16, N * D, err, false) && alloc(d_v16, N * D, err, false);
#if defined(STRATA_VIT_HIP)
        d_y16 = d_pv16 = nullptr;
        y16_elems = pv16_elems = 0;
        if (ok && hpa16) { y16_elems = R * std::max<size_t>(3 * D, F); ok = alloc(d_y16, y16_elems, err, false); }
        if (ok && hpa16_att) { pv16_elems = N * D; ok = alloc(d_pv16, pv16_elems, err, false); }
#endif
#if !defined(STRATA_VIT_HIP)
        if (ok && gemm_f16acc) {
            y16_cuda_elems = R * std::max<size_t>(3 * D, F);
            ok = alloc(d_y16_cuda, y16_cuda_elems, err, false);
        }
        if (cuda_fa) {
            sp_elems = 0;   // FlashAttention needs no materialized score buffer d_S
        } else
#endif
        if (ok && !alloc(d_S, sp_elems, err, false)) {
            // no room for the large chunk (a small card, or the engine beside the reader): the 16 MB chunk instead, slower, never an error
            ok = false;
            if (budget != kScoreElems) {
                err.clear();
                sp_elems = std::min<size_t>((size_t) g.heads * N * Np, std::max<size_t>(kScoreElems, (size_t) g.heads * Np * 64));
                ok = alloc(d_S, sp_elems, err, false);
            }
        }
        d_out = d_ctx;
        if (!ok) { cap_patches = 0; return false; }
        cap_patches = patches;
        return true;
    }
};

// cudaSetDevice, which makes the context.  On an integrated GPU in a Linux CUDA build a "out of memory" is tried again (vit_gpu.h, vit_gpu_retry_context); anywhere
// else this is the one call it was.  Returns the error of the last call; the runtime's own error state is cleared after each failure.
static cudaError_t set_device_retrying(int device) {
    int retries = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        const cudaError_t e = cudaSetDevice(device);
        if (e == cudaSuccess) {
            if (retries > 0 && std::getenv("STRATA_VIT_PROF"))
                std::fprintf(stderr, "vit-prof: GPU context made after %d retries, %.2f s\n", retries, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            return e;
        }
        (void) cudaGetLastError();
#if defined(__linux__) && !defined(STRATA_VIT_HIP)   // SPARK-CTX-RETRY
        int integrated = 0;
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device) != cudaSuccess) { integrated = 0; (void) cudaGetLastError(); }
        if (vit_gpu_retry_context(true, integrated != 0, e == cudaErrorMemoryAllocation, retries)) {
            ++retries;
            std::this_thread::sleep_for(std::chrono::milliseconds(kVitCtxWaitMs));
            continue;
        }
#endif
        return e;
    }
}

VitGpu::VitGpu() : impl_(new VitGpuImpl()) {}
VitGpu::~VitGpu() = default;
size_t VitGpu::device_bytes() const { return impl_->bytes; }
bool VitGpu::gpu_prep_enabled() const {
#if !defined(STRATA_VIT_HIP)
    return impl_->gpu_prep;
#else
    return false;
#endif
}
bool VitGpu::batch_enabled() const {
#if !defined(STRATA_VIT_HIP)
    return impl_->batch_on && impl_->cuda_fa && impl_->full_batch && impl_->gpu_prep;
#else
    return false;
#endif
}

bool VitGpu::available(std::string& why) {
    int n = 0;
    const cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess || n <= 0) { why = e != cudaSuccess ? std::string("no GPU runtime: ") + cudaGetErrorString(e) : "no GPU found"; (void) cudaGetLastError(); return false; }
    return true;
}

std::string VitGpu::arch_name() {
#if defined(STRATA_VIT_HIP)
    hipDeviceProp_t p;
    if (hipGetDeviceProperties(&p, 0) != hipSuccess) { (void) hipGetLastError(); return ""; }
    return p.gcnArchName;
#else
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) { (void) cudaGetLastError(); return ""; }
    return "sm_" + std::to_string(p.major) + std::to_string(p.minor);
#endif
}

bool VitGpu::load(const Gguf& gg, const VitGeometry& g, int device, int max_patches, std::string& err) {
    VitGpuImpl& m = *impl_;
    std::string why;
    if (!vit_geometry_supported(g, why)) { err = "this tower is not supported: " + why; return false; }
    m.g = g;
    m.device = device;
#if defined(STRATA_VIT_HIP)
    bool fa_default = false;      // the fused attention is the default on gfx1151 (below); STRATA_VIT_FA overrides it either way
#endif
#if !defined(STRATA_VIT_HIP)
    bool pascal = false;
    bool can_cuda_fa = false;
    bool can_fa_f16acc = false;
    bool auto_cuda_fast = false;
    bool consumer_f16acc = false;
    int cc_major = 0, cc_minor = 0;
    {   // Pascal (compute capability 6.x): the larger score chunk below; BF16 matrices take K_HF as on every other CUDA card (see bf16_mode).
        // sm_75+ with head_dim <= 96 and head_dim % 8 == 0 is eligible for CUDA Tensor Core FlashAttention (STRATA_VIT_CUDA_FA).
        // sm_80+ is eligible for FP16 per-tile MMA accum (STRATA_VIT_FA_F16ACC).
        // Consumer GeForce / workstation Ampere, Ada, and Blackwell (sm_86, sm_89, sm_120, sm_121) have 2x FP16-accum Tensor Core
        // throughput vs FP32-accum, so they enable FA_F16ACC and GEMM_F16ACC by default; datacenter sm_80/90/100 run FP32-accum
        // at full rate and keep FP32-accum by default. STRATA_VISION_FAST=0 / STRATA_AUTO_OPT=0 / STRATA_DEFAULTS=026 restore baseline.
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, device) == cudaSuccess) {
            cc_major = p.major;
            cc_minor = p.minor;
            const int cc = p.major * 10 + p.minor;
            if (p.major == 6) pascal = true;
            if (cc >= 75) auto_cuda_fast = true;
            if (cc >= 75 && g.head_dim <= kVitGpuMaxHeadDim && (g.head_dim % 8 == 0))
                can_cuda_fa = true;
            if (p.major >= 8 && can_cuda_fa) can_fa_f16acc = true;
            if (cc == 86 || cc == 89 || cc == 120 || cc == 121) consumer_f16acc = true;
        }
        (void) cudaGetLastError();
    }
    const bool want_cuda_fa = vit_env_flag("STRATA_VIT_CUDA_FA", true, auto_cuda_fast);
    m.cuda_fa = want_cuda_fa && can_cuda_fa;
    m.fa_f16acc = m.cuda_fa && can_fa_f16acc && vit_env_flag("STRATA_VIT_FA_F16ACC", true, auto_cuda_fast && consumer_f16acc);
    m.full_batch = vit_env_flag("STRATA_VIT_FULL_BATCH", true, auto_cuda_fast);
    m.gpu_prep = vit_env_flag("STRATA_VIT_GPU_PREP", true, auto_cuda_fast);
    m.use_cublaslt = vit_env_flag("STRATA_VIT_CUBLASLT", true, auto_cuda_fast);
    m.gemm_f16acc = vit_env_flag("STRATA_VIT_GEMM_F16ACC", consumer_f16acc, auto_cuda_fast && consumer_f16acc);
    m.batch_on = vit_env_flag("STRATA_VIT_BATCH", true, auto_cuda_fast);
    if (const char* e = std::getenv("STRATA_VIT_BATCH_MAX_PATCHES")) {
        const int v = std::atoi(e);
        if (v >= 256) { m.batch_max_patches = v; m.batch_max_patches_env = true; }
    }
    if (const char* e = std::getenv("STRATA_VIT_FA_UNITS")) { const long long u = std::atoll(e); if (u >= (1LL << 20)) m.cuda_fa_units = u; }
#else
    {   // gfx1151 (Strix Halo): every product with a 16-bit result and float32 accumulation, BF16 matrices held as F16, so all of them run rocBLAS's tuned
        // HH_HPA kernels (F16 results, 10-bit mantissa).  Strix, 18 pictures at 1,024 tokens: Qwen3.8 0.54-0.83 of mtmd-HIP's time (median 0.66), Qwen3.6
        // 0.57-0.91 (median 0.67), rule 1 and 2 pass on both, byte-identical in and across processes; the BF16 results of BB_HPA missed rule 1 on 3 of the
        // Qwen3.8 pictures and rule 2 on 3 (RESULTS-OWN-3V.md PART F2/F3).  STRATA_VIT_HPA16, STRATA_VIT_HPA16_ATT and STRATA_VIT_BF16_AS_F16 = 0 turn each off.
        // The fused attention k_attn_fa_gfx11 is on by default there too (Strix, RESULTS-OWN-3V.md PART F8): attention 0.50 of the default's time on the 1,024-token
        // picture, the whole picture 0.84-0.90, rule 1 and 2 on 18 of 18 pictures on both models, byte-identical in and across processes, longest launch 6 ms
        // (17 ms at 65,536 patches, which read 0.999693 against mtmd-CPU).  STRATA_VIT_FA=0 turns it off.  gfx1151 only: gfx1103 and the other gfx11 cards keep it off
        // until they have their own gate.
        hipDeviceProp_t p;
        // BF16 matrices: K_HF (F16 inputs) as on every other card since 0.2.16; K_BH (the BF16-rounded inputs, gfx1151's default until then) left Qwen3.8's
        // code4217.png at 0.998547 against the float32 reference on Strix.  STRATA_VIT_BF16_AS_F16=1 gives K_BH back.
        if (hipGetDeviceProperties(&p, device) == hipSuccess && vit_gpu_is_gfx1151(p.gcnArchName)) {
            m.hpa16 = m.hpa16_att = true;
            fa_default = p.warpSize == 32 && g.head_dim <= 96 && g.head_dim % 8 == 0;
        }
        (void) hipGetLastError();
    }
#endif
    m.bf16_mode = vit_gpu_bf16_mode(std::getenv("STRATA_VIT_BF16_AS_F16"), m.bf16_mode);
    if (const char* e = std::getenv("STRATA_VIT_Q8_EXPAND")) m.q8_expand = std::atoi(e) != 0;
    m.trace = std::getenv("STRATA_TRACE") != nullptr;
    {
        const cudaError_t se = set_device_retrying(device);
        if (se != cudaSuccess) { err = std::string("cannot use GPU ") + std::to_string(device) + ": " + cudaGetErrorString(se); return false; }
    }
    if (cublasCreate(&m.blas) != CUBLAS_STATUS_SUCCESS) { err = "cannot create the BLAS handle"; return false; }
#if !defined(STRATA_VIT_HIP)
    m.cuda_lt_setup();
    if (m.cuda_fa || m.full_batch || m.gpu_prep || m.use_cublaslt || m.gemm_f16acc || m.batch_on || (want_cuda_fa && !can_cuda_fa))
        std::fprintf(stderr, "strata-vision: CUDA sm_%d%d fast flags: cuda_fa=%s, full_batch=%d, gpu_prep=%d, cublaslt=%d, gemm_f16acc=%d, batch=%d\n",
                     cc_major, cc_minor,
                     m.cuda_fa ? (m.fa_f16acc ? "on(f16acc)" : "on(f32acc)") : (want_cuda_fa ? "unavailable(<sm_75 or hd%8!=0)" : "off"),
                     m.full_batch ? 1 : 0, m.gpu_prep ? 1 : 0, m.use_cublaslt ? 1 : 0, m.gemm_f16acc ? 1 : 0,
                     (m.batch_on && m.cuda_fa && m.full_batch && m.gpu_prep) ? 1 : 0);
#endif
#if defined(STRATA_VIT_HIPBLASLT)
    m.lt_setup();
#endif
#if defined(STRATA_VIT_HIP)
    if (const char* e = std::getenv("STRATA_VIT_HPA16")) m.hpa16 = std::atoi(e) != 0;
    if (const char* e = std::getenv("STRATA_VIT_HPA16_ATT")) m.hpa16_att = std::atoi(e) != 0;
    if (m.hpa16 || m.hpa16_att)
        std::fprintf(stderr, "vit-hpa16: 16-bit results with float32 accumulation for %s%s%s\n", m.hpa16 ? "the weight products" : "",
                     m.hpa16 && m.hpa16_att ? " and " : "", m.hpa16_att ? "the attention's P*V product" : "");
    bool want_fa = fa_default;
    if (const char* e = std::getenv("STRATA_VIT_FA")) want_fa = std::atoi(e) != 0;
    if (want_fa) {
        hipDeviceProp_t p;
        if (hipGetDeviceProperties(&p, device) == hipSuccess && std::string(p.gcnArchName).rfind("gfx11", 0) == 0 && p.warpSize == 32 && g.head_dim <= 96 && g.head_dim % 8 == 0)
            m.fa = true;
        (void) hipGetLastError();
        std::fprintf(stderr, "vit-fa: fused attention %s\n", m.fa ? "on (gfx11 WMMA)" : "asked for but not available on this card (gfx11, wave32, head size <= 96 and a multiple of 8 only)");
    }
    if (const char* e = std::getenv("STRATA_VIT_FA_UNITS")) { const long long u = std::atoll(e); if (u >= (1LL << 20)) m.fa_units = u; }
#endif
    // the patch embedding: the two temporal taps summed, kept in float32 (a small matrix)
    {
        const GgufTensorInfo* t0 = gg.tensor("v.patch_embd.weight");
        if (!t0) { err = "the mmproj file lacks v.patch_embd.weight"; return false; }
        std::vector<float> w0((size_t) t0->nelem()), w1;
        if (!gg.read_f32(*t0, w0.data(), err)) return false;
        if (g.patch_taps == 2) {
            const GgufTensorInfo* t1 = gg.tensor("v.patch_embd.weight.1");
            w1.resize(w0.size());
            if (!t1 || !gg.read_f32(*t1, w1.data(), err)) { if (err.empty()) err = "the mmproj file lacks v.patch_embd.weight.1"; return false; }
            for (size_t i = 0; i < w0.size(); ++i) w0[i] += w1[i];
        }
        if (!m.alloc(m.patch_w, w0.size(), err, true)) return false;
        if (cudaMemcpy(m.patch_w, w0.data(), w0.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
    }
#if !defined(STRATA_VIT_HIP)
    uint16_t** const mm0_b16_dst = m.use_cublaslt ? &m.mm0_b16 : nullptr;
#else
    uint16_t** const mm0_b16_dst = nullptr;
#endif
    if (!m.upload_f32(m.patch_b, gg, "v.patch_embd.bias", err) || !m.upload_f32(m.pos, gg, "v.position_embd.weight", err) ||
        !m.upload_f32(m.post_w, gg, "v.post_ln.weight", err) || !m.upload_f32(m.post_b, gg, "v.post_ln.bias", err) ||
        !m.upload_matrix(m.mm0, gg, "mm.0.weight", err) || !m.upload_f32(m.mm0_b, gg, "mm.0.bias", err, mm0_b16_dst) ||
        !m.upload_matrix(m.mm2, gg, "mm.2.weight", err) || !m.upload_f32(m.mm2_b, gg, "mm.2.bias", err))
        return false;
    m.layers.assign((size_t) g.layers, DevLayer{});
    for (int il = 0; il < g.layers; ++il) {
        DevLayer& L = m.layers[(size_t) il];
        const std::string p = "v.blk." + std::to_string(il) + ".";
#if !defined(STRATA_VIT_HIP)
        uint16_t** const up_b16_dst = m.use_cublaslt ? &L.up_b16 : nullptr;
#else
        uint16_t** const up_b16_dst = nullptr;
#endif
        if (!m.upload_f32(L.ln1_w, gg, p + "ln1.weight", err) || !m.upload_f32(L.ln1_b, gg, p + "ln1.bias", err) ||
            !m.upload_f32(L.ln2_w, gg, p + "ln2.weight", err) || !m.upload_f32(L.ln2_b, gg, p + "ln2.bias", err) ||
            !m.upload_matrix(L.qkv, gg, p + "attn_qkv.weight", err) || !m.upload_f32(L.qkv_b, gg, p + "attn_qkv.bias", err) ||
            !m.upload_matrix(L.o, gg, p + "attn_out.weight", err) || !m.upload_f32(L.o_b, gg, p + "attn_out.bias", err) ||
            !m.upload_matrix(L.up, gg, p + "ffn_up.weight", err) || !m.upload_f32(L.up_b, gg, p + "ffn_up.bias", err, up_b16_dst) ||
            !m.upload_matrix(L.down, gg, p + "ffn_down.weight", err) || !m.upload_f32(L.down_b, gg, p + "ffn_down.bias", err))
            return false;
    }
    if (m.q8_scratch_elems > 0 && !m.alloc(m.d_q8_f16, m.q8_scratch_elems, err, true)) return false;
    m.n_weight_allocs = m.allocs.size();
    if (m.trace && !m.f16_notes.empty()) {
        for (const VitGpuImpl::F16Note& f : m.f16_notes)
            std::fprintf(stderr, "vit-f16 trace: %s %s, %lld of %lld weights not exact in F16 (%lld beyond its range), largest error %.3g\n", f.name.c_str(),
                         f.kind == K_HF ? "F16" : "BF16", f.c.not_exact, f.n, f.c.overflow, f.c.max_abs_error);
    }
#if !defined(STRATA_VIT_HIP)
    // Pascal with 16-bit matrices (F16, or BF16 held as F16): a 32M-score attention chunk (64 MB): the P*V product's tile is only partly used with a head
    // size of 72, and more queries per product made a 1,024-token picture 1,242 -> 1,064 ms on a P100 (BF16 file: at 1,362 MiB against mtmd-GPU's 1,364;
    // RESULTS-OWN-3V.md 16.1).  F16 file (Qwen3.6) on a P100: 1,243 -> 1,064 ms, 270 -> 263 ms at 350 tokens, rule 1 unchanged (min / mean 0.999865 / 0.999969 on 18 pictures)
    // (RESULTS-OWN-3V.md PART G), 48 MB more than the 16 MB chunk.
    if (pascal && !m.layers.empty() && (m.layers[0].qkv.kind == K_BH || m.layers[0].qkv.kind == K_HF || m.layers[0].qkv.kind == K_F16)) m.kScoreElems = (size_t) 32 << 20;
#endif
    if (const char* e = std::getenv("STRATA_VIT_REF_ROUND")) m.round_out = std::atoi(e) != 0;
    if (const char* e = std::getenv("STRATA_VIT_ROWS")) {
        const int v = std::atoi(e);
        if (v >= 16) {
            m.kRows = v;
#if !defined(STRATA_VIT_HIP)
            m.rows_env = true;
#endif
        }
    }
    if (const char* e = std::getenv("STRATA_VIT_SCORES")) { const int v = std::atoi(e); if (v >= 1) { m.kScoreElems = (size_t) v << 20; m.scores_env = true; } }
    // STRATA_VIT_SCORES_LARGE (M elements, a diagnostic): the chunk above 16,384 patches; a size the GPU cannot hold tests the fallback to the default chunk
    if (const char* e = std::getenv("STRATA_VIT_SCORES_LARGE")) { const long v = std::atol(e); if (v >= 1) m.kScoreElemsLarge = (size_t) v << 20; }
    if (const char* e = std::getenv("STRATA_VIT_NPAD")) { const int v = std::atoi(e); if (v >= 8 && v % 8 == 0) m.n_pad = v; }
    if (const char* e = std::getenv("STRATA_VIT_QALIGN")) { const int v = std::atoi(e); if (v >= 1) m.q_align = v; }
    return m.size_buffers(std::max(max_patches, 16), err);
}

namespace {

#if !defined(STRATA_VIT_HIP)
struct VarlenBatchCtx {
    const BatchImgMeta* d_meta = nullptr;
    const BatchImgMeta* h_meta = nullptr;
    int B = 0;
    const FaBlockDesc* d_descs = nullptr;
    int total_blocks = 0;
    int n_total = 0;
    std::vector<BatchOutItem>* outs = nullptr;
    size_t b0 = 0;
};

// GPU-side Pillow-exact bicubic resize + fused pad/normalize/2x2 patchify for one RGB8 image,
// writing directly into `patch_dst` ([pw*ph][3*P*P] float32). `patch_reserve_bytes` is the total
// live patch-matrix prefix at d_arena[0] so scratch carves cleanly from the free tail of d_arena.
bool gpu_prep_one_u8(VitGpuImpl& m, const ImageU8& src, Size2 t, VitResizeMode mode,
                     size_t patch_reserve_bytes, float* patch_dst, std::string& err) {
    const VitGeometry& g = m.g;
    const int P = g.patch, pw = t.w / P, ph = t.h / P, N = pw * ph, nbx = pw / 2;

    int nw = t.w, nh = t.h, left = 0, top = 0;
    if (mode != VitResizeMode::Stretch) {
        const double r = std::min((double) t.w / (double) src.w, (double) t.h / (double) src.h);
        nw = std::min(t.w, (int) std::ceil((double) src.w * r));
        nh = std::min(t.h, (int) std::ceil((double) src.h * r));
        if (nw != t.w || nh != t.h) {
            left = (t.w - nw) / 2;
            top = (t.h - nh) / 2;
        }
    }
    const bool need_x = (nw != src.w);
    const bool need_y = (nh != src.h);

    ExactTaps tx, ty;
    std::vector<int32_t> taps_packed;
    size_t off_tx_first = 0, off_tx_count = 0, off_tx_w = 0;
    size_t off_ty_first = 0, off_ty_count = 0, off_ty_w = 0;
    auto append_i32 = [&](const std::vector<int32_t>& v) -> size_t {
        const size_t off = taps_packed.size();
        taps_packed.insert(taps_packed.end(), v.begin(), v.end());
        return off;
    };
    if (need_x) {
        tx = exact_make_taps(src.w, nw);
        off_tx_first = append_i32(tx.first);
        off_tx_count = append_i32(tx.count);
        off_tx_w = append_i32(tx.w);
    }
    if (need_y) {
        ty = exact_make_taps(src.h, nh);
        off_ty_first = append_i32(ty.first);
        off_ty_count = append_i32(ty.count);
        off_ty_w = append_i32(ty.w);
    }

    const size_t src_bytes = VitGpuImpl::align256((size_t) src.w * src.h * 3);
    const size_t mid_bytes = (need_x && need_y) ? VitGpuImpl::align256((size_t) nw * src.h * 3) : 0;
    const size_t dst_bytes = (need_x || need_y) ? VitGpuImpl::align256((size_t) nw * nh * 3) : 0;
    const size_t taps_bytes = VitGpuImpl::align256(taps_packed.size() * sizeof(int32_t));
    const size_t prep_total = src_bytes + mid_bytes + dst_bytes + taps_bytes;

    uint8_t* prep_base = nullptr;
    if (m.full_batch && patch_reserve_bytes + prep_total <= m.arena_bytes) {
        prep_base = (uint8_t*) m.d_arena + patch_reserve_bytes;   // zero extra VRAM!
    } else {
        if (!m.ensure_prep_buf(prep_total, err)) return false;
        prep_base = (uint8_t*) m.d_prep_buf;
    }

    uint8_t* d_u8_src = prep_base;
    uint8_t* d_u8_mid = d_u8_src + src_bytes;
    uint8_t* d_u8_dst = d_u8_mid + mid_bytes;
    int32_t* d_taps = (int32_t*) (d_u8_dst + dst_bytes);

    const size_t raw_bytes = src.rgb.size();
    if (m.ensure_pin_u8(raw_bytes)) {
        std::memcpy(m.h_pin_u8, src.rgb.data(), raw_bytes);
        if (cudaMemcpy(d_u8_src, m.h_pin_u8, raw_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = std::string("GPU copy failed (u8): ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    } else {
        if (cudaMemcpy(d_u8_src, src.rgb.data(), raw_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = std::string("GPU copy failed (u8): ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (!taps_packed.empty()) {
        if (cudaMemcpy(d_taps, taps_packed.data(), taps_packed.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = std::string("GPU copy failed (taps): ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }

    const uint8_t* d_resized = d_u8_src;
    if (need_x && !need_y) {
        const dim3 gx((unsigned) ((nw + 15) / 16), (unsigned) ((src.h + 15) / 16));
        k_resize_x_u8<<<gx, dim3(16, 16)>>>(d_u8_src, src.w, src.h, d_u8_dst, nw,
                                            d_taps + off_tx_first, d_taps + off_tx_count, d_taps + off_tx_w, tx.stride);
        d_resized = d_u8_dst;
    } else if (!need_x && need_y) {
        const dim3 gy((unsigned) ((nw + 15) / 16), (unsigned) ((nh + 15) / 16));
        k_resize_y_u8<<<gy, dim3(16, 16)>>>(d_u8_src, nw, src.h, d_u8_dst, nh,
                                            d_taps + off_ty_first, d_taps + off_ty_count, d_taps + off_ty_w, ty.stride);
        d_resized = d_u8_dst;
    } else if (need_x && need_y) {
        const dim3 gx((unsigned) ((nw + 15) / 16), (unsigned) ((src.h + 15) / 16));
        k_resize_x_u8<<<gx, dim3(16, 16)>>>(d_u8_src, src.w, src.h, d_u8_mid, nw,
                                            d_taps + off_tx_first, d_taps + off_tx_count, d_taps + off_tx_w, tx.stride);
        const dim3 gy((unsigned) ((nw + 15) / 16), (unsigned) ((nh + 15) / 16));
        k_resize_y_u8<<<gy, dim3(16, 16)>>>(d_u8_mid, nw, src.h, d_u8_dst, nh,
                                            d_taps + off_ty_first, d_taps + off_ty_count, d_taps + off_ty_w, ty.stride);
        d_resized = d_u8_dst;
    }
    k_rgb_u8_to_patches<<<N, 256>>>(d_resized, nw, nh, left, top, nbx, P,
                                    g.mean[0], g.mean[1], g.mean[2], g.stdv[0], g.stdv[1], g.stdv[2], patch_dst);
    const cudaError_t pe = cudaGetLastError();
    if (pe != cudaSuccess) { err = std::string("GPU preprocessing failed: ") + cudaGetErrorString(pe); return false; }
    return true;
}
#endif

// Shared forward pass once the [N][3*P*P] float32 patch matrix is already on the device (in d_arena[0] when full_batch, else d_ctx).
// When `varlen != nullptr` (CUDA varlen batching), runs a packed multi-image micro-batch of `varlen->n_total` patches.
bool encode_from_patch_matrix(VitGpuImpl& m, int pw, int ph, std::vector<float>& rows, int& nx, int& ny, std::string& err,
                              bool prof, double pt[11], double& pmark, bool is_gpu_prep
#if !defined(STRATA_VIT_HIP)
                              , const VarlenBatchCtx* varlen = nullptr
#endif
                              ) {
    const VitGeometry& g = m.g;
    const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn;
#if !defined(STRATA_VIT_HIP)
    const int N = varlen ? varlen->n_total : (pw * ph);
#else
    const int N = pw * ph;
#endif
    const int nbx = pw / 2;
    const int K0 = 3 * P * P;
    nx = pw / 2;
    ny = ph / 2;
    auto sync_err = [&](const char* what) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { err = std::string(what) + ": " + cudaGetErrorString(e); return false; }
        return true;
    };
    auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    auto stage = [&](int i) {
        if (!prof) return;
        (void) cudaDeviceSynchronize();
        const double now = pclock();
        pt[i] += now - pmark;
        pmark = now;
    };

#if !defined(STRATA_VIT_HIP)
    float* const patch_in = m.full_batch ? (float*) m.d_arena : m.d_ctx;
#else
    float* const patch_in = m.d_ctx;
#endif
    // patch embedding (float32 GEMM), then bias + position
    DevW pw_w;
    pw_w.p = m.patch_w; pw_w.kind = K_F32; pw_w.rows = D; pw_w.cols = K0;
    if (!m.gemm(pw_w, patch_in, N, m.d_x, CUDA_R_32F, err)) return false;
#if !defined(STRATA_VIT_HIP)
    if (varlen) k_patch_post_varlen<<<N, 256>>>(m.d_x, m.patch_b, m.pos, g.pos_grid, varlen->d_meta, varlen->B, D);
    else
#endif
        k_patch_post<<<N, 256>>>(m.d_x, m.patch_b, m.pos, g.pos_grid, pw, ph, nbx, D);
    if (!sync_err("patch embedding")) return false;
    stage(1);

    const float theta_scale = powf(g.rope_theta, -2.0f / (float) (HD / 2));
    const float kq_scale = 1.0f / sqrtf((float) HD);
    const int M = N / 4;

#if !defined(STRATA_VIT_HIP)
    if (m.full_batch) {
        // Precompute 2D RoPE cos/sin once per image/micro-batch (zero powf/sincosf in the 27-layer loop).
        if (varlen) k_build_rope_2d_varlen<<<N, 64>>>(m.d_rope_cos, m.d_rope_sin, N, varlen->d_meta, varlen->B, HD, theta_scale);
        else k_build_rope_2d<<<N, 64>>>(m.d_rope_cos, m.d_rope_sin, N, nbx, HD, theta_scale);
        if (!sync_err("precompute 2D RoPE")) return false;

        uint8_t* const base = (uint8_t*) m.d_arena;
        const size_t qkv16_one = VitGpuImpl::align256((size_t) N * D * 2);
        const size_t off_after_qkv16 = std::max(3 * qkv16_one, VitGpuImpl::align256((size_t) N * D * 4));
        const size_t off_ctx = std::max(off_after_qkv16, VitGpuImpl::align256((size_t) N * D * 2) + VitGpuImpl::align256((size_t) N * D * 4));
        const size_t ctx_elems_cur = std::max({(size_t) N * D, (size_t) N * K0, (size_t) M * (size_t) g.out_dim});
        const size_t off_s = off_ctx + VitGpuImpl::align256(ctx_elems_cur * 4);

        uint16_t* const d_q16 = (uint16_t*) (base + 0);
        uint16_t* const d_k16 = (uint16_t*) (base + qkv16_one);
        uint16_t* const d_v16 = (uint16_t*) (base + 2 * qkv16_one);
        float* const d_ctx = (float*) (base + off_ctx);
        uint16_t* const d_S = (uint16_t*) (base + off_s);
        float* const d_out = (float*) base;

        auto pick_balanced = [](size_t total, size_t max_fit) -> int {
            if (max_fit >= total) return (int) total;
            const size_t cap = std::max<size_t>(1, max_fit);
            const size_t nchunks = (total + cap - 1) / cap;
            return (int) ((total + nchunks - 1) / nchunks);
        };

        // Pick largest balanced chunk sizes that fit inside m.arena_bytes (or honor STRATA_VIT_ROWS).
        // When single-chunk QKV fits with d_a_qkv aliasing d_v16 (dead during QKV GEMM, >= align256(N*D*4)),
        // we save N*D*2 bytes and run full N=8192 (1920x1080) as a single chunk!
        const bool qkv_single_alias = !m.rows_env && (off_after_qkv16 + VitGpuImpl::align256((size_t) N * 3 * D * 4) <= m.arena_bytes);
        int R_qkv = N;
        uint16_t* d_a_qkv = nullptr;
        float* d_y_qkv = nullptr;
        if (qkv_single_alias) {
            R_qkv = N;
            d_a_qkv = (uint16_t*) (base + 2 * qkv16_one);     // aliases d_v16 (strictly >= align256(N*D*4) = end of d_y_down)
            d_y_qkv = (float*) (base + off_after_qkv16);
        } else {
            const size_t qkv_avail = m.arena_bytes > off_after_qkv16 + 512 ? m.arena_bytes - off_after_qkv16 - 512 : 0;
            size_t max_r_qkv = qkv_avail / ((size_t) D * 14);
            if (m.rows_env) max_r_qkv = std::min<size_t>(max_r_qkv, (size_t) m.kRows);
            R_qkv = pick_balanced((size_t) N, std::max<size_t>(1, max_r_qkv));
            while (R_qkv > 1 && off_after_qkv16 + VitGpuImpl::align256((size_t) R_qkv * D * 2) + VitGpuImpl::align256((size_t) R_qkv * 3 * D * 4) > m.arena_bytes)
                R_qkv = (R_qkv + 1) / 2;
            d_a_qkv = (uint16_t*) (base + off_after_qkv16);
            d_y_qkv = (float*) (base + off_after_qkv16 + VitGpuImpl::align256((size_t) R_qkv * D * 2));
        }

        int R_o = m.rows_env ? std::min(N, m.kRows) : N;

        // Non-Lt FFN chunk size (also used as fallback if cuBLASLt fused GELU_BIAS is unavailable for a layer/shape).
        const size_t ffn_avail = m.arena_bytes > 768 ? m.arena_bytes - 768 : 0;
        size_t max_r_ffn = ffn_avail / ((size_t) D * 2 + (size_t) F * 6);
        if (m.rows_env) max_r_ffn = std::min<size_t>(max_r_ffn, (size_t) m.kRows);
        int R_ffn = pick_balanced((size_t) N, std::max<size_t>(1, max_r_ffn));
        auto ffn_bytes = [&](int r) {
            const size_t of16 = std::max(VitGpuImpl::align256((size_t) r * D * 4),
                                         VitGpuImpl::align256((size_t) r * D * 2) + VitGpuImpl::align256((size_t) r * F * 4));
            return of16 + VitGpuImpl::align256((size_t) r * F * 2);
        };
        while (R_ffn > 1 && ffn_bytes(R_ffn) > m.arena_bytes) R_ffn = (R_ffn + 1) / 2;

        // Single-chunk cuBLASLt fused GELU_BIAS FFN layout: d_a_ffn / d_y_down at [0, 4ND), d_f16_lt at [4ND, 4ND + 2NF).
        const size_t off_f16_lt = std::max(VitGpuImpl::align256((size_t) N * D * 4), VitGpuImpl::align256((size_t) N * D * 2));
        const bool ffn_lt_fits_single = !m.rows_env && (off_f16_lt + VitGpuImpl::align256((size_t) N * F * 2) <= m.arena_bytes);
        uint16_t* const d_f16_lt = (uint16_t*) (base + off_f16_lt);
        auto layer_can_lt_up = [&](const DevLayer& L) -> bool {
            return m.use_cublaslt && !m.round_out && L.up_b16 != nullptr &&
                   L.up.kind != K_F32 && L.down.kind == L.up.kind && (L.up.kind == K_F16 || L.up.kind == K_HF);
        };

        const size_t off_mm = std::max(off_after_qkv16, VitGpuImpl::align256((size_t) M * (size_t) g.out_dim * 4));
        const bool mm0_can_lt = m.use_cublaslt && !m.round_out && m.mm0_b16 != nullptr &&
                                m.mm0.kind != K_F32 && m.mm2.kind == m.mm0.kind && (m.mm0.kind == K_F16 || m.mm0.kind == K_HF);
        const bool mm0_lt_fits_single = mm0_can_lt && !m.rows_env &&
                                        (off_mm + VitGpuImpl::align256((size_t) M * 4 * D * 2) + VitGpuImpl::align256((size_t) M * (size_t) g.merger_hidden * 2) <= m.arena_bytes);
        const size_t mm_avail = m.arena_bytes > off_mm + 768 ? m.arena_bytes - off_mm - 768 : 0;
        size_t max_rm = mm_avail / ((size_t) 4 * D * 2 + (size_t) g.merger_hidden * 6);
        if (m.rows_env) max_rm = std::min<size_t>(max_rm, (size_t) std::max(1, m.kRows / 4));
        int RM = pick_balanced((size_t) M, std::max<size_t>(1, max_rm));
        auto mm_bytes = [&](int rm) {
            return off_mm + VitGpuImpl::align256((size_t) rm * 4 * D * 2) +
                   VitGpuImpl::align256((size_t) rm * (size_t) g.merger_hidden * 4) +
                   VitGpuImpl::align256((size_t) rm * (size_t) g.merger_hidden * 2);
        };
        while (RM > 1 && mm_bytes(RM) > m.arena_bytes) RM = (RM + 1) / 2;
        const bool mm_single_any = mm0_lt_fits_single || (RM == M);

        uint16_t* const d_a_o = (uint16_t*) (base + 0);
        float* const d_y_o = (float*) (base + VitGpuImpl::align256((size_t) R_o * D * 2));
        uint16_t* const d_a_ffn = (uint16_t*) (base + 0);
        float* const d_y_ffn = (float*) (base + VitGpuImpl::align256((size_t) R_ffn * D * 2));
        float* const d_y_down = (float*) (base + 0);
        const size_t off_f16 = std::max(VitGpuImpl::align256((size_t) R_ffn * D * 4),
                                        VitGpuImpl::align256((size_t) R_ffn * D * 2) + VitGpuImpl::align256((size_t) R_ffn * F * 4));
        uint16_t* const d_f16 = (uint16_t*) (base + off_f16);
        uint16_t* const d_a_mm = (uint16_t*) (base + off_mm);
        float* const d_y_mm = (float*) (base + off_mm + VitGpuImpl::align256((size_t) RM * 4 * D * 2));
        uint16_t* const d_f16_mm = (uint16_t*) (base + off_mm + VitGpuImpl::align256((size_t) RM * 4 * D * 2) +
                                                VitGpuImpl::align256((size_t) RM * (size_t) g.merger_hidden * 4));
        uint16_t* const d_f16_mm_lt = (uint16_t*) (base + off_mm + VitGpuImpl::align256((size_t) M * 4 * D * 2));

        bool ln1_ready = false;
        bool post_ln_ready = false;
        const int n_layers = (int) m.layers.size();
        for (int il = 0; il < n_layers; ++il) {
            const DevLayer& L = m.layers[(size_t) il];
            const bool ffn_lt_single = ffn_lt_fits_single && layer_can_lt_up(L);
            const bool ffn_single = ffn_lt_single || (R_ffn == N);

            // Phase 1: LN1 + QKV + precomputed 2D RoPE
            if (R_qkv == N) {
                if (!ln1_ready) k_layernorm<<<N, 256>>>(m.d_x, L.ln1_w, L.ln1_b, g.eps, D, d_a_qkv, (int) L.qkv.kind);
                if (!m.gemm(L.qkv, d_a_qkv, N, d_y_qkv, VitGpuImpl::dtype(L.qkv.kind), err)) return false;
                k_qkv_rope_precomp<<<N, 256>>>(d_y_qkv, L.qkv_b, m.d_rope_cos, m.d_rope_sin, 0, H, HD, kq_scale, d_q16, d_k16, d_v16);
            } else {
                if (!m.dequant_q8(L.qkv, err)) return false;   // hoist Q8_0 dequant outside chunk loop
                for (int r0 = 0; r0 < N; r0 += R_qkv) {
                    const int rc = std::min(R_qkv, N - r0);
                    k_layernorm<<<rc, 256>>>(m.d_x + (size_t) r0 * D, L.ln1_w, L.ln1_b, g.eps, D, d_a_qkv, (int) L.qkv.kind);
                    if (!m.gemm(L.qkv, d_a_qkv, rc, d_y_qkv, VitGpuImpl::dtype(L.qkv.kind), err, true)) return false;
                    k_qkv_rope_precomp<<<rc, 256>>>(d_y_qkv, L.qkv_b, m.d_rope_cos, m.d_rope_sin, r0, H, HD, kq_scale, d_q16, d_k16, d_v16);
                }
            }
            ln1_ready = false;
            stage(2);

            // Phase 2: Attention (CUDA Tensor Core FlashAttention — varlen or single-image — or cuBLAS fallback)
            if (varlen) {
                launch_attn_fa_cuda_varlen(d_q16, d_k16, d_v16, d_ctx, varlen->d_descs, varlen->total_blocks, H, HD, D, D, D, D, 1.0f, m.fa_f16acc);
                if (!sync_err("CUDA varlen FlashAttention")) return false;
            } else if (m.cuda_fa) {
                const long long qf_raw = std::max<long long>(fa_cuda_detail::kFaBr, m.cuda_fa_units / ((long long) N * H));
                const int qf = (int) std::min<long long>((qf_raw / fa_cuda_detail::kFaBr) * fa_cuda_detail::kFaBr,
                                                         ((long long) N + fa_cuda_detail::kFaBr - 1) / fa_cuda_detail::kFaBr * fa_cuda_detail::kFaBr);
                for (int q0 = 0; q0 < N; q0 += qf) {
                    const int qc = std::min(qf, N - q0);
                    launch_attn_fa_cuda(d_q16, d_k16, d_v16, d_ctx, N, q0, qc, H, HD, D, D, D, D, 1.0f, m.fa_f16acc);
                }
                if (!sync_err("CUDA FlashAttention")) return false;
            } else {
                const int Np = (int) m.padded((size_t) N);
                int QC = (int) std::max<size_t>(1, std::min<size_t>((size_t) N, m.sp_elems / ((size_t) H * Np)));
                const int qa = m.align_for((size_t) N);
                if (qa > 1 && QC < N && QC >= qa) QC -= QC % qa;
                for (int q0 = 0; q0 < N; q0 += QC) {
                    const int qc = std::min(QC, N - q0);
                    if (!m.bgemm(true, false, N, qc, HD, d_k16, CUDA_R_16F, D, HD, d_q16 + (size_t) q0 * D, CUDA_R_16F, D, HD, d_S, CUDA_R_16F, Np,
                                 (long long) qc * Np, H, err))
                        return false;
                    stage(8);
                    if (N <= kSoftmaxThreads * kSoftmaxPer) softmax_rows(d_S, N, Np, H * qc);
                    else k_softmax_rows_long<<<H * qc, kSoftmaxThreads>>>(d_S, N, Np);
                    stage(9);
                    if (!m.bgemm(false, false, HD, qc, N, d_v16, CUDA_R_16F, D, HD, d_S, CUDA_R_16F, Np, (long long) qc * Np, d_ctx + (size_t) q0 * D,
                                 CUDA_R_32F, D, HD, H, err))
                        return false;
                }
            }
            stage(3);

            // Phase 3: O-projection (fused residual + LN2 -> d_a_ffn when single-chunk FFN)
            bool ln2_ready = false;
            if (R_o == N) {
                k_cast<<<VitGpuImpl::blocks_for((size_t) N * D), 256>>>(d_ctx, (size_t) N * D, d_a_o, (int) L.o.kind);
                if (!m.gemm(L.o, d_a_o, N, d_y_o, VitGpuImpl::dtype(L.o.kind), err)) return false;
                if (ffn_single) {
                    k_add_bias_res_ln_cast<<<N, 256>>>(m.d_x, d_y_o, L.o_b, L.ln2_w, L.ln2_b, g.eps, D, d_a_ffn, (int) L.up.kind);
                    ln2_ready = true;
                } else {
                    k_add_bias_res<<<N, 256>>>(m.d_x, d_y_o, L.o_b, D);
                }
            } else {
                if (!m.dequant_q8(L.o, err)) return false;
                for (int r0 = 0; r0 < N; r0 += R_o) {
                    const int rc = std::min(R_o, N - r0);
                    k_cast<<<VitGpuImpl::blocks_for((size_t) rc * D), 256>>>(d_ctx + (size_t) r0 * D, (size_t) rc * D, d_a_o, (int) L.o.kind);
                    if (!m.gemm(L.o, d_a_o, rc, d_y_o, VitGpuImpl::dtype(L.o.kind), err, true)) return false;
                    k_add_bias_res<<<rc, 256>>>(m.d_x + (size_t) r0 * D, d_y_o, L.o_b, D);
                }
            }
            stage(4);

            // Phase 4: FFN (cuBLASLt fused GELU_BIAS F16 out when active; fused residual + next LN1 / post LN when single-chunk)
            bool ffn_done = false;
            if (ffn_lt_single) {
                if (!ln2_ready) k_layernorm<<<N, 256>>>(m.d_x, L.ln2_w, L.ln2_b, g.eps, D, d_a_ffn, (int) L.up.kind);
                const int lt_rc = m.lt_gemm_gelu_bias(L.up, d_a_ffn, N, L.up_b16, d_f16_lt, err);
                if (lt_rc < 0) return false;
                if (lt_rc > 0) {
                    if (!m.gemm(L.down, d_f16_lt, N, d_y_down, VitGpuImpl::dtype(L.down.kind), err)) return false;
                    if (il + 1 < n_layers && R_qkv == N) {
                        const DevLayer& Ln = m.layers[(size_t) (il + 1)];
                        k_add_bias_res_ln_cast<<<N, 256>>>(m.d_x, d_y_down, L.down_b, Ln.ln1_w, Ln.ln1_b, g.eps, D, d_a_qkv, (int) Ln.qkv.kind);
                        ln1_ready = true;
                    } else if (il + 1 == n_layers && mm_single_any) {
                        k_add_bias_res_ln_cast<<<N, 256>>>(m.d_x, d_y_down, L.down_b, m.post_w, m.post_b, g.eps, D, d_a_mm, (int) m.mm0.kind);
                        post_ln_ready = true;
                    } else {
                        k_add_bias_res<<<N, 256>>>(m.d_x, d_y_down, L.down_b, D);
                    }
                    ffn_done = true;
                }
            }
            if (!ffn_done) {
                if (R_ffn == N) {
                    if (!ln2_ready) k_layernorm<<<N, 256>>>(m.d_x, L.ln2_w, L.ln2_b, g.eps, D, d_a_ffn, (int) L.up.kind);
                    if (!m.gemm(L.up, d_a_ffn, N, d_y_ffn, VitGpuImpl::dtype(L.up.kind), err)) return false;
                    k_bias_gelu_cast<<<N, 256>>>(d_y_ffn, L.up_b, F, d_f16, (int) L.down.kind);
                    if (!m.gemm(L.down, d_f16, N, d_y_down, VitGpuImpl::dtype(L.down.kind), err)) return false;
                    if (il + 1 < n_layers && R_qkv == N) {
                        const DevLayer& Ln = m.layers[(size_t) (il + 1)];
                        k_add_bias_res_ln_cast<<<N, 256>>>(m.d_x, d_y_down, L.down_b, Ln.ln1_w, Ln.ln1_b, g.eps, D, d_a_qkv, (int) Ln.qkv.kind);
                        ln1_ready = true;
                    } else if (il + 1 == n_layers && mm_single_any) {
                        k_add_bias_res_ln_cast<<<N, 256>>>(m.d_x, d_y_down, L.down_b, m.post_w, m.post_b, g.eps, D, d_a_mm, (int) m.mm0.kind);
                        post_ln_ready = true;
                    } else {
                        k_add_bias_res<<<N, 256>>>(m.d_x, d_y_down, L.down_b, D);
                    }
                } else {
                    const bool can_lt_chunk = layer_can_lt_up(L);
                    for (int r0 = 0; r0 < N; r0 += R_ffn) {
                        const int rc = std::min(R_ffn, N - r0);
                        k_layernorm<<<rc, 256>>>(m.d_x + (size_t) r0 * D, L.ln2_w, L.ln2_b, g.eps, D, d_a_ffn, (int) L.up.kind);
                        int lt_rc = can_lt_chunk ? m.lt_gemm_gelu_bias(L.up, d_a_ffn, rc, L.up_b16, d_f16, err) : 0;
                        if (lt_rc < 0) return false;
                        if (lt_rc == 0) {
                            if (!m.gemm(L.up, d_a_ffn, rc, d_y_ffn, VitGpuImpl::dtype(L.up.kind), err)) return false;
                            k_bias_gelu_cast<<<rc, 256>>>(d_y_ffn, L.up_b, F, d_f16, (int) L.down.kind);
                        }
                        if (!m.gemm(L.down, d_f16, rc, d_y_down, VitGpuImpl::dtype(L.down.kind), err)) return false;
                        k_add_bias_res<<<rc, 256>>>(m.d_x + (size_t) r0 * D, d_y_down, L.down_b, D);
                    }
                }
            }
            stage(5);
        }
        if (!sync_err("the layers")) return false;

        // Phase 5: Merger / projector
        bool mm_done = false;
        if (mm0_lt_fits_single) {
            if (!post_ln_ready) k_layernorm<<<N, 256>>>(m.d_x, m.post_w, m.post_b, g.eps, D, d_a_mm, (int) m.mm0.kind);
            const int lt_rc = m.lt_gemm_gelu_bias(m.mm0, d_a_mm, M, m.mm0_b16, d_f16_mm_lt, err);
            if (lt_rc < 0) return false;
            if (lt_rc > 0) {
                if (!m.gemm(m.mm2, d_f16_mm_lt, M, d_out, VitGpuImpl::dtype(m.mm2.kind), err)) return false;
                k_add_bias<<<M, 256>>>(d_out, m.mm2_b, g.out_dim);
                mm_done = true;
            }
        }
        if (!mm_done) {
            if (RM == M) {
                if (!post_ln_ready) k_layernorm<<<N, 256>>>(m.d_x, m.post_w, m.post_b, g.eps, D, d_a_mm, (int) m.mm0.kind);
                if (!m.gemm(m.mm0, d_a_mm, M, d_y_mm, VitGpuImpl::dtype(m.mm0.kind), err)) return false;
                k_bias_gelu_cast<<<M, 256>>>(d_y_mm, m.mm0_b, g.merger_hidden, d_f16_mm, (int) m.mm2.kind);
                if (!m.gemm(m.mm2, d_f16_mm, M, d_out, VitGpuImpl::dtype(m.mm2.kind), err)) return false;
                k_add_bias<<<M, 256>>>(d_out, m.mm2_b, g.out_dim);
            } else {
                for (int r0 = 0; r0 < M; r0 += RM) {
                    const int rc = std::min(RM, M - r0);
                    k_layernorm<<<rc * 4, 256>>>(m.d_x + (size_t) r0 * 4 * D, m.post_w, m.post_b, g.eps, D, d_a_mm, (int) m.mm0.kind);
                    int lt_rc = mm0_can_lt ? m.lt_gemm_gelu_bias(m.mm0, d_a_mm, rc, m.mm0_b16, d_f16_mm, err) : 0;
                    if (lt_rc < 0) return false;
                    if (lt_rc == 0) {
                        if (!m.gemm(m.mm0, d_a_mm, rc, d_y_mm, VitGpuImpl::dtype(m.mm0.kind), err)) return false;
                        k_bias_gelu_cast<<<rc, 256>>>(d_y_mm, m.mm0_b, g.merger_hidden, d_f16_mm, (int) m.mm2.kind);
                    }
                    if (!m.gemm(m.mm2, d_f16_mm, rc, d_out + (size_t) r0 * g.out_dim, VitGpuImpl::dtype(m.mm2.kind), err)) return false;
                    k_add_bias<<<rc, 256>>>(d_out + (size_t) r0 * g.out_dim, m.mm2_b, g.out_dim);
                }
            }
        }
        if (!sync_err("the projector")) return false;
        stage(6);

        const size_t out_elems = (size_t) M * (size_t) g.out_dim;
        if (varlen) {
            const float* host_flat = nullptr;
            std::vector<float> flat_fallback;
            if (m.ensure_pin_f32(out_elems)) {
                if (cudaMemcpy(m.h_pin_f32, d_out, out_elems * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    err = std::string("GPU copy failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                host_flat = m.h_pin_f32;
            } else {
                flat_fallback.resize(out_elems);
                if (cudaMemcpy(flat_fallback.data(), d_out, out_elems * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    err = std::string("GPU copy failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                host_flat = flat_fallback.data();
            }
            for (int bi = 0; bi < varlen->B; ++bi) {
                const BatchImgMeta& im = varlen->h_meta[bi];
                const size_t tok_off = (size_t) (im.patch_off / 4);
                const size_t tok_cnt = (size_t) ((im.pw * im.ph) / 4);
                BatchOutItem& o = (*varlen->outs)[varlen->b0 + (size_t) bi];
                o.nx = im.pw / 2;
                o.ny = im.ph / 2;
                o.rows.resize(tok_cnt * (size_t) g.out_dim);
                std::memcpy(o.rows.data(), host_flat + tok_off * (size_t) g.out_dim, tok_cnt * (size_t) g.out_dim * 4);
            }
        } else {
            rows.resize(out_elems);
            if (m.ensure_pin_f32(out_elems)) {
                if (cudaMemcpy(m.h_pin_f32, d_out, out_elems * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    err = std::string("GPU copy failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                std::memcpy(rows.data(), m.h_pin_f32, out_elems * 4);
            } else {
                if (cudaMemcpy(rows.data(), d_out, out_elems * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    err = std::string("GPU copy failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
        }
        stage(7);
        if (prof) {
            if (varlen)
                std::fprintf(stderr, "vit-prof batch B=%d N=%d: gpu-prep %.2f, patch-embed %.2f, ln+qkv %.2f, attention %.2f (%s), o-proj %.2f, ffn %.2f, merger %.2f, copy-out %.2f ms\n",
                             varlen->B, N, pt[0], pt[1], pt[2], pt[3],
                             m.fa_f16acc ? "cuda-fa-f16acc" : "cuda-fa", pt[4], pt[5], pt[6], pt[7]);
            else if (m.cuda_fa)
                std::fprintf(stderr, "vit-prof N=%d: %s %.2f, patch-embed %.2f, ln+qkv %.2f, attention %.2f (%s), o-proj %.2f, ffn %.2f, merger %.2f, copy-out %.2f ms\n",
                             N, is_gpu_prep ? "gpu-prep" : "patch-matrix", pt[0], pt[1], pt[2], pt[3],
                             m.fa_f16acc ? "cuda-fa-f16acc" : "cuda-fa", pt[4], pt[5], pt[6], pt[7]);
            else
                std::fprintf(stderr, "vit-prof N=%d: %s %.2f, patch-embed %.2f, ln+qkv %.2f, attention %.2f (S product %.2f, softmax %.2f), o-proj %.2f, ffn %.2f, merger %.2f, copy-out %.2f ms\n",
                             N, is_gpu_prep ? "gpu-prep" : "patch-matrix", pt[0], pt[1], pt[2], pt[3] + pt[8] + pt[9], pt[8], pt[9], pt[4], pt[5], pt[6], pt[7]);
        }
        return true;
    }
#endif

    // Default / baseline path (100% byte-identical when opt-in flags are off; also supports standalone STRATA_VIT_CUDA_FA=1).
    const int R = m.kRows;
    uint16_t* const a16 = m.d_a;
    for (const DevLayer& L : m.layers) {
        for (int r0 = 0; r0 < N; r0 += R) {      // the fused projection in chunks of rows (norm, product); q and k get their rotary, all three go to F16
            const int rows_c = std::min(R, N - r0);
            k_layernorm<<<rows_c, 256>>>(m.d_x + (size_t) r0 * D, L.ln1_w, L.ln1_b, g.eps, D, a16, (int) L.qkv.kind);
            if (!m.gemm(L.qkv, a16, rows_c, m.d_y, VitGpuImpl::dtype(L.qkv.kind), err)) return false;
            k_qkv_rope<<<rows_c, 256>>>(m.d_y, L.qkv_b, r0, nbx, H, HD, theta_scale, kq_scale, m.d_q16, m.d_k16, m.d_v16);
        }
        stage(2);
        // per chunk of queries: S = K Q^T (one batched product over the heads), softmax, O = V P (a head's matrix is a column slice of the [N][D] arrays:
        // leading dimension D, batch stride HD)
        const int Np = (int) m.padded((size_t) N);      // the score rows' leading dimension (see size_buffers)
        int QC = (int) std::max<size_t>(1, std::min<size_t>((size_t) N, m.sp_elems / ((size_t) H * Np)));
        const int qa = m.align_for((size_t) N);
        if (qa > 1 && QC < N && QC >= qa) QC -= QC % qa;
#if !defined(STRATA_VIT_HIP)
        if (m.cuda_fa) {
            const long long qf_raw = std::max<long long>(fa_cuda_detail::kFaBr, m.cuda_fa_units / ((long long) N * H));
            const int qf = (int) std::min<long long>((qf_raw / fa_cuda_detail::kFaBr) * fa_cuda_detail::kFaBr,
                                                     ((long long) N + fa_cuda_detail::kFaBr - 1) / fa_cuda_detail::kFaBr * fa_cuda_detail::kFaBr);
            for (int q0 = 0; q0 < N; q0 += qf) {
                const int qc = std::min(qf, N - q0);
                launch_attn_fa_cuda(m.d_q16, m.d_k16, m.d_v16, m.d_ctx, N, q0, qc, H, HD, D, D, D, D, 1.0f, m.fa_f16acc);
            }
            if (!sync_err("CUDA FlashAttention")) return false;
        } else
#endif
#if defined(STRATA_VIT_HIP)
        if (m.fa) {      // the fused attention, in launches of at most fa_units query x key x head triples (multiples of 64 queries)
            long long qf = std::max<long long>(kFaQ, m.fa_units / ((long long) N * H));
            qf = std::min<long long>((qf / kFaQ) * kFaQ, ((long long) N + kFaQ - 1) / kFaQ * kFaQ);
            const int NT = (HD + 15) / 16;
            for (int q0 = 0; q0 < N; q0 += (int) qf) {
                const int qc = (int) std::min<long long>(qf, N - q0);
                const dim3 grid((unsigned) ((qc + kFaQ - 1) / kFaQ), (unsigned) H);
                const double t0 = prof ? pclock() : 0.0;
                switch (NT) {
                    case 1: k_attn_fa_gfx11<1><<<grid, 128>>>(m.d_q16, m.d_k16, m.d_v16, m.d_ctx, N, q0, qc, D, HD); break;
                    case 2: k_attn_fa_gfx11<2><<<grid, 128>>>(m.d_q16, m.d_k16, m.d_v16, m.d_ctx, N, q0, qc, D, HD); break;
                    case 3: k_attn_fa_gfx11<3><<<grid, 128>>>(m.d_q16, m.d_k16, m.d_v16, m.d_ctx, N, q0, qc, D, HD); break;
                    case 4: k_attn_fa_gfx11<4><<<grid, 128>>>(m.d_q16, m.d_k16, m.d_v16, m.d_ctx, N, q0, qc, D, HD); break;
                    case 5: k_attn_fa_gfx11<5><<<grid, 128>>>(m.d_q16, m.d_k16, m.d_v16, m.d_ctx, N, q0, qc, D, HD); break;
                    default: k_attn_fa_gfx11<6><<<grid, 128>>>(m.d_q16, m.d_k16, m.d_v16, m.d_ctx, N, q0, qc, D, HD); break;
                }
                if (prof) {
                    (void) cudaDeviceSynchronize();
                    m.fa_longest_ms = std::max(m.fa_longest_ms, pclock() - t0);
                }
            }
            if (!sync_err("the fused attention")) return false;
        } else
#endif
        for (int q0 = 0; q0 < N; q0 += QC) {
            const int qc = std::min(QC, N - q0);
            if (!m.bgemm(true, false, N, qc, HD, m.d_k16, CUDA_R_16F, D, HD, m.d_q16 + (size_t) q0 * D, CUDA_R_16F, D, HD, m.d_S, CUDA_R_16F, Np,
                         (long long) qc * Np, H, err))
                return false;
            stage(8);
            if (N <= kSoftmaxThreads * kSoftmaxPer) softmax_rows(m.d_S, N, Np, H * qc);
            else k_softmax_rows_long<<<H * qc, kSoftmaxThreads>>>(m.d_S, N, Np);
            stage(9);
            if (!m.bgemm(false, false, HD, qc, N, m.d_v16, CUDA_R_16F, D, HD, m.d_S, CUDA_R_16F, Np, (long long) qc * Np, m.d_ctx + (size_t) q0 * D,
                         CUDA_R_32F, D, HD, H, err))
                return false;
        }
        stage(3);
        for (int r0 = 0; r0 < N; r0 += R) {      // the output projection in chunks: the context rows to the 16-bit input, the product, added to the residual
            const int rows_c = std::min(R, N - r0);
            k_cast<<<VitGpuImpl::blocks_for((size_t) rows_c * D), 256>>>(m.d_ctx + (size_t) r0 * D, (size_t) rows_c * D, a16, (int) L.o.kind);
            if (!m.gemm(L.o, a16, rows_c, m.d_y, VitGpuImpl::dtype(L.o.kind), err)) return false;
            k_add_bias_res<<<rows_c, 256>>>(m.d_x + (size_t) r0 * D, m.d_y, L.o_b, D);
        }
        stage(4);
        for (int r0 = 0; r0 < N; r0 += R) {      // the feed-forward block in chunks: norm, up, GELU, down, added to the residual
            const int rows_c = std::min(R, N - r0);
            k_layernorm<<<rows_c, 256>>>(m.d_x + (size_t) r0 * D, L.ln2_w, L.ln2_b, g.eps, D, a16, (int) L.up.kind);
            int lt_rc = 0;
#if !defined(STRATA_VIT_HIP)
            if (m.use_cublaslt && !m.round_out && L.up_b16 && L.up.kind != K_F32 && L.down.kind == L.up.kind && (L.up.kind == K_F16 || L.up.kind == K_HF))
                lt_rc = m.lt_gemm_gelu_bias(L.up, a16, rows_c, L.up_b16, m.d_f16, err);
            if (lt_rc < 0) return false;
#endif
            if (lt_rc == 0) {
                if (!m.gemm(L.up, a16, rows_c, m.d_y, VitGpuImpl::dtype(L.up.kind), err)) return false;
                k_bias_gelu_cast<<<rows_c, 256>>>(m.d_y, L.up_b, F, m.d_f16, (int) L.down.kind);
            }
            if (!m.gemm(L.down, m.d_f16, rows_c, m.d_y, VitGpuImpl::dtype(L.down.kind), err)) return false;
            k_add_bias_res<<<rows_c, 256>>>(m.d_x + (size_t) r0 * D, m.d_y, L.down_b, D);
        }
        stage(5);
    }
    if (!sync_err("the layers")) return false;
    // post norm (into the merger's input kind), then the merger on 4-patch rows, in chunks
    const int RM = std::max(1, R / 4);      // a chunk of RM merged rows is 4 * RM tokens: R rows of the 16-bit input
    for (int r0 = 0; r0 < M; r0 += RM) {
        const int rows_c = std::min(RM, M - r0);
        k_layernorm<<<rows_c * 4, 256>>>(m.d_x + (size_t) r0 * 4 * D, m.post_w, m.post_b, g.eps, D, a16, (int) m.mm0.kind);
        int lt_rc = 0;
#if !defined(STRATA_VIT_HIP)
        if (m.use_cublaslt && !m.round_out && m.mm0_b16 && m.mm0.kind != K_F32 && m.mm2.kind == m.mm0.kind && (m.mm0.kind == K_F16 || m.mm0.kind == K_HF))
            lt_rc = m.lt_gemm_gelu_bias(m.mm0, a16, rows_c, m.mm0_b16, m.d_f16, err);
        if (lt_rc < 0) return false;
#endif
        if (lt_rc == 0) {
            if (!m.gemm(m.mm0, a16, rows_c, m.d_y, VitGpuImpl::dtype(m.mm0.kind), err)) return false;
            k_bias_gelu_cast<<<rows_c, 256>>>(m.d_y, m.mm0_b, g.merger_hidden, m.d_f16, (int) m.mm2.kind);
        }
        if (!m.gemm(m.mm2, m.d_f16, rows_c, m.d_out + (size_t) r0 * g.out_dim, VitGpuImpl::dtype(m.mm2.kind), err)) return false;
        k_add_bias<<<rows_c, 256>>>(m.d_out + (size_t) r0 * g.out_dim, m.mm2_b, g.out_dim);
    }
    if (!sync_err("the projector")) return false;
    stage(6);
    rows.resize((size_t) M * g.out_dim);
    if (cudaMemcpy(rows.data(), m.d_out, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = std::string("GPU copy failed: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    stage(7);
    if (prof) {
#if !defined(STRATA_VIT_HIP)
        if (m.cuda_fa)
            std::fprintf(stderr, "vit-prof N=%d: %s %.2f, patch-embed %.2f, ln+qkv %.2f, attention %.2f (%s), o-proj %.2f, ffn %.2f, merger %.2f, copy-out %.2f ms\n",
                         N, is_gpu_prep ? "gpu-prep" : "patch-matrix", pt[0], pt[1], pt[2], pt[3],
                         m.fa_f16acc ? "cuda-fa-f16acc" : "cuda-fa", pt[4], pt[5], pt[6], pt[7]);
        else
#endif
            std::fprintf(stderr, "vit-prof N=%d: %s %.2f, patch-embed %.2f, ln+qkv %.2f, attention %.2f (S product %.2f, softmax %.2f), o-proj %.2f, ffn %.2f, merger %.2f, copy-out %.2f ms\n",
                         N, is_gpu_prep ? "gpu-prep" : "patch-matrix", pt[0], pt[1], pt[2], pt[3] + pt[8] + pt[9], pt[8], pt[9], pt[4], pt[5], pt[6], pt[7]);
    }
#if defined(STRATA_VIT_HIP)
    if (prof && m.fa) {
        std::fprintf(stderr, "vit-prof fa: longest fused-attention launch %.2f ms (STRATA_VIT_FA_UNITS %lld)\n", m.fa_longest_ms, m.fa_units);
        m.fa_longest_ms = 0.0;
    }
#endif
    return true;
}

}  // namespace

bool VitGpu::encode(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
    VitGpuImpl& m = *impl_;
    const VitGeometry& g = m.g;
    if (m.layers.empty()) { err = "the tower is not loaded"; return false; }
    if (img.w <= 0 || img.h <= 0 || img.w % g.align() != 0 || img.h % g.align() != 0) { err = "the picture size is not a multiple of patch * merge"; return false; }
    if (g.head_dim > 96 || g.head_dim % 4 != 0) { err = "this head size is not handled by the GPU attention kernel"; return false; }
    const int P = g.patch, pw = img.w / P, ph = img.h / P, N = pw * ph, nbx = pw / 2;
    if (cudaSetDevice(m.device) != cudaSuccess) { err = "cannot use the GPU"; return false; }
    if (!m.size_buffers(N, err)) return false;
    // STRATA_VIT_PROF=1 (a diagnostic, stderr only, off by default): the time of each stage, the GPU synchronised after every stage
    static const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
    double pt[11] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double pmark = prof ? pclock() : 0.0;
    const int K0 = 3 * P * P;
    const size_t pm_elems = (size_t) N * (size_t) K0;
    const size_t plane = (size_t) img.w * (size_t) img.h;
    auto build_pm = [&](float* pm) {
        for (int t = 0; t < N; ++t) {
            const int b = t / 4, r = t % 4, py = 2 * (b / nbx) + r / 2, px = 2 * (b % nbx) + r % 2;
            float* a = pm + (size_t) t * K0;
            for (int c = 0; c < 3; ++c)
                for (int ky = 0; ky < P; ++ky)
                    std::memcpy(a + (size_t) c * P * P + (size_t) ky * P,
                                &img.chw[c * plane + (size_t) (py * P + ky) * img.w + (size_t) px * P], (size_t) P * sizeof(float));
        }
    };
#if !defined(STRATA_VIT_HIP)
    float* const patch_dst = m.full_batch ? (float*) m.d_arena : m.d_ctx;
    if (m.full_batch && m.ensure_pin_f32(pm_elems)) {
        build_pm(m.h_pin_f32);
        if (cudaMemcpy(patch_dst, m.h_pin_f32, pm_elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
    } else
#else
    float* const patch_dst = m.d_ctx;
#endif
    {
        std::vector<float> pm(pm_elems);
        build_pm(pm.data());
        if (cudaMemcpy(patch_dst, pm.data(), pm_elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
    }
    if (prof) {
        (void) cudaDeviceSynchronize();
        const double now = pclock();
        pt[0] += now - pmark;
        pmark = now;
    }
    return encode_from_patch_matrix(m, pw, ph, rows, nx, ny, err, prof, pt, pmark, false);
}

bool VitGpu::encode_u8(const ImageU8& src, int min_tokens, int max_tokens, VitResizeMode mode,
                       std::vector<float>& rows, int& nx, int& ny, std::string& err) {
    VitGpuImpl& m = *impl_;
    const VitGeometry& g = m.g;
    if (m.layers.empty()) { err = "the tower is not loaded"; return false; }
    if (src.w <= 0 || src.h <= 0 || src.rgb.size() != (size_t) src.w * src.h * 3) { err = "the picture is empty"; return false; }
    if (g.head_dim > 96 || g.head_dim % 4 != 0) { err = "this head size is not handled by the GPU attention kernel"; return false; }
    const Size2 t = prepared_size(src.w, src.h, g, min_tokens, max_tokens);
    if (t.w <= 0 || t.h <= 0 || t.w % g.align() != 0 || t.h % g.align() != 0) { err = "the picture has no usable size"; return false; }
#if !defined(STRATA_VIT_HIP)
    if (m.gpu_prep) {
        const int P = g.patch, pw = t.w / P, ph = t.h / P, N = pw * ph;
        if (cudaSetDevice(m.device) != cudaSuccess) { err = "cannot use the GPU"; return false; }
        if (!m.size_buffers(N, err)) return false;

        static const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
        double pt[11] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double pmark = prof ? pclock() : 0.0;

        const int K0 = 3 * P * P;
        const size_t patch_bytes = VitGpuImpl::align256((size_t) N * K0 * 4);
        float* const patch_dst = m.full_batch ? (float*) m.d_arena : m.d_ctx;
        if (!gpu_prep_one_u8(m, src, t, mode, patch_bytes, patch_dst, err)) return false;
        if (prof) {
            (void) cudaDeviceSynchronize();
            const double now = pclock();
            pt[0] += now - pmark;
            pmark = now;
        }
        return encode_from_patch_matrix(m, pw, ph, rows, nx, ny, err, prof, pt, pmark, true);
    }
#endif
    // Fallback when gpu_prep is disabled (or on HIP): CPU resize + normalize -> encode().
    ImageU8 r;
    if (mode == VitResizeMode::Stretch) resize_bicubic(src, r, t.w, t.h);
    else resize_pad_ceil(src, r, t);
    PreparedImage prep;
    prep.w = t.w;
    prep.h = t.h;
    const size_t n = (size_t) t.w * t.h;
    prep.chw.resize(3 * n);
    for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) prep.chw[c * n + i] = ((float) r.rgb[i * 3 + c] / 255.0f - g.mean[c]) / g.stdv[c];
    return encode(prep, rows, nx, ny, err);
}

bool VitGpu::encode_u8_batch(const std::vector<BatchU8Item>& items, std::vector<BatchOutItem>& outs, std::string& err) {
    outs.clear();
    outs.resize(items.size());
    if (items.empty()) return true;
    VitGpuImpl& m = *impl_;
    const VitGeometry& g = m.g;
    if (m.layers.empty()) { err = "the tower is not loaded"; return false; }
    if (g.head_dim > 96 || g.head_dim % 4 != 0) { err = "this head size is not handled by the GPU attention kernel"; return false; }
    for (size_t i = 0; i < items.size(); ++i) {
        if (!items[i].src || items[i].src->w <= 0 || items[i].src->h <= 0 ||
            items[i].src->rgb.size() != (size_t) items[i].src->w * items[i].src->h * 3) {
            err = "batch item " + std::to_string(i) + " is empty";
            return false;
        }
    }
    if (!batch_enabled() || items.size() == 1) {
        for (size_t i = 0; i < items.size(); ++i) {
            if (!encode_u8(*items[i].src, items[i].min_tokens, items[i].max_tokens, items[i].mode,
                           outs[i].rows, outs[i].nx, outs[i].ny, err))
                return false;
        }
        return true;
    }
#if !defined(STRATA_VIT_HIP)
    const int P = g.patch, K0 = 3 * P * P;
    std::vector<Size2> item_sz(items.size());
    std::vector<int> item_N(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        const Size2 t = prepared_size(items[i].src->w, items[i].src->h, g, items[i].min_tokens, items[i].max_tokens);
        if (t.w <= 0 || t.h <= 0 || t.w % g.align() != 0 || t.h % g.align() != 0) {
            err = "batch item " + std::to_string(i) + " has no usable size";
            return false;
        }
        item_sz[i] = t;
        item_N[i] = (t.w / P) * (t.h / P);
    }

    const int batch_cap = m.batch_max_patches_env ? m.batch_max_patches : std::max(m.cap_patches, 8192);
    const int br = fa_cuda_br(m.fa_f16acc);
    static const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
    auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };

    size_t b0 = 0;
    while (b0 < items.size()) {
        size_t b1 = b0 + 1;
        int n_total = item_N[b0];
        while (b1 < items.size() && n_total + item_N[b1] <= batch_cap) {
            n_total += item_N[b1];
            ++b1;
        }
        const int B = (int) (b1 - b0);
        if (B == 1) {
            if (!encode_u8(*items[b0].src, items[b0].min_tokens, items[b0].max_tokens, items[b0].mode,
                           outs[b0].rows, outs[b0].nx, outs[b0].ny, err))
                return false;
            b0 = b1;
            continue;
        }

        if (cudaSetDevice(m.device) != cudaSuccess) { err = "cannot use the GPU"; return false; }
        if (!m.size_buffers(n_total, err)) return false;

        double pt[11] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        double pmark = prof ? pclock() : 0.0;

        // Build host BatchImgMeta[B] and FaBlockDesc[total_blocks] and upload in one H2D copy.
        std::vector<BatchImgMeta> meta((size_t) B);
        std::vector<FaBlockDesc> descs;
        descs.reserve((size_t) (n_total / br + B));
        int patch_off = 0;
        for (int bi = 0; bi < B; ++bi) {
            const Size2 t = item_sz[b0 + (size_t) bi];
            const int pw = t.w / P, ph = t.h / P, ni = pw * ph;
            meta[(size_t) bi] = BatchImgMeta{patch_off, pw, ph, pw / 2};
            for (int q_off = 0; q_off < ni; q_off += br) descs.push_back(FaBlockDesc{patch_off, ni, q_off});
            patch_off += ni;
        }
        const size_t meta_bytes = VitGpuImpl::align256((size_t) B * sizeof(BatchImgMeta));
        const size_t desc_bytes = VitGpuImpl::align256(descs.size() * sizeof(FaBlockDesc));
        const size_t aux_total = meta_bytes + desc_bytes;
        if (!m.ensure_batch_aux(aux_total, err)) return false;
        std::vector<uint8_t> aux_host(aux_total, 0);
        std::memcpy(aux_host.data(), meta.data(), (size_t) B * sizeof(BatchImgMeta));
        std::memcpy(aux_host.data() + meta_bytes, descs.data(), descs.size() * sizeof(FaBlockDesc));
        if (cudaMemcpy(m.d_batch_aux, aux_host.data(), aux_total, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = std::string("GPU copy failed (batch meta): ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        const BatchImgMeta* d_meta = (const BatchImgMeta*) m.d_batch_aux;
        const FaBlockDesc* d_descs = (const FaBlockDesc*) ((const uint8_t*) m.d_batch_aux + meta_bytes);

        // Stage 0: GPU-prep all B images into packed d_arena[0 .. n_total * K0].
        const size_t patch_reserve_bytes = VitGpuImpl::align256((size_t) n_total * K0 * 4);
        float* const d_patch_base = (float*) m.d_arena;
        for (int bi = 0; bi < B; ++bi) {
            const BatchU8Item& it = items[b0 + (size_t) bi];
            float* const dst_bi = d_patch_base + (size_t) meta[(size_t) bi].patch_off * K0;
            if (!gpu_prep_one_u8(m, *it.src, item_sz[b0 + (size_t) bi], it.mode, patch_reserve_bytes, dst_bi, err))
                return false;
        }
        if (prof) {
            (void) cudaDeviceSynchronize();
            const double now = pclock();
            pt[0] += now - pmark;
            pmark = now;
        }

        VarlenBatchCtx vctx;
        vctx.d_meta = d_meta;
        vctx.h_meta = meta.data();
        vctx.B = B;
        vctx.d_descs = d_descs;
        vctx.total_blocks = (int) descs.size();
        vctx.n_total = n_total;
        vctx.outs = &outs;
        vctx.b0 = b0;

        std::vector<float> unused_rows;
        int unused_nx = 0, unused_ny = 0;
        if (!encode_from_patch_matrix(m, 0, 0, unused_rows, unused_nx, unused_ny, err, prof, pt, pmark, true, &vctx))
            return false;
        b0 = b1;
    }
    return true;
#else
    return false;
#endif
}

}  // namespace strata_vit
