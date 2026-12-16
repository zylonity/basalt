#pragma once
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstring>

namespace basalt::kernels::ampere {
__device__ __forceinline__ unsigned bits(__half2 x) { return *reinterpret_cast<unsigned*>(&x); }
__device__ __forceinline__ __half2 half2(unsigned x) { return *reinterpret_cast<__half2*>(&x); }
__host__ __device__ __forceinline__ unsigned fp4_half(unsigned code) {
    constexpr unsigned long long lo = 0x3e003c0038000000ull, hi = 0x4600440042004000ull;
    return (static_cast<unsigned>(((code & 4) ? hi : lo) >> ((code & 3) * 16)) & 0xffffu) | ((code & 8) << 12);
}
__device__ __forceinline__ float fp4_value(unsigned code) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(fp4_half(code))));
}
__host__ __device__ __forceinline__ unsigned fp8_half(unsigned code) {
    const unsigned magnitude = code & 127u, sign = (code & 128u) << 8;
    if (magnitude == 127u) return 0x7fffu;
    if (magnitude < 8u) {
        constexpr unsigned long long lo = 0x1e001c0018000000ull, hi = 0x2300220021002000ull;
        const auto table = (magnitude & 4u) ? hi : lo;
        return sign | (static_cast<unsigned>(table >> ((magnitude & 3u) * 16)) & 65535u);
    }
    return sign | ((magnitude + 64u) << 7);
}
__device__ __forceinline__ float fp8_value(unsigned code) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(fp8_half(code))));
}
__host__ __device__ __forceinline__ unsigned fp4_pair(unsigned codes) {
    return fp4_half(codes & 15) | (fp4_half((codes >> 4) & 15) << 16);
}
__host__ __device__ __forceinline__ unsigned fp8_pair(unsigned codes) {
    return fp8_half(codes & 255) | (fp8_half((codes >> 8) & 255) << 16);
}
__host__ __device__ __forceinline__ unsigned quant_fp4(float x) {
    unsigned raw;
    memcpy(&raw, &x, sizeof raw);
    if ((raw & 0x7fffffffu) > 0x7f800000u) return 7;
    const float v = fabsf(x);
    unsigned c = v > 5.f ? 7 : v >= 3.5f ? 6 : v > 2.5f ? 5 : v >= 1.75f ? 4 :
                 v > 1.25f ? 3 : v >= .75f ? 2 : v > .25f ? 1 : 0;
    return c | ((raw >> 28) & 8);
}
__host__ __device__ __forceinline__ unsigned quant_fp4_pair(float lo, float hi) {
    return quant_fp4(lo) | (quant_fp4(hi) << 4);
}
__device__ __forceinline__ void mma_half(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Repack each byte fragment once for the products that share it.
template <int Step>
__device__ __forceinline__ void fp8_a(unsigned (&h)[4], const unsigned* a) {
    const int lane = threadIdx.x & 31, g = lane & ~3, t = lane & 3;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int k = Step * 16 + (j / 2) * 8 + t * 2;
        const unsigned v = __shfl_sync(0xffffffffu, a[(k / 16) * 2 + (j & 1)], g + (k % 16) / 4);
        h[j] = fp8_pair(v >> ((k & 3) * 8));
    }
}
template <int Step>
__device__ __forceinline__ void fp8_b(unsigned (&h)[2], unsigned b0, unsigned b1) {
    const int lane = threadIdx.x & 31, g = lane & ~3, t = lane & 3;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int k = Step * 16 + j * 8 + t * 2;
        const unsigned v = __shfl_sync(0xffffffffu, k < 16 ? b0 : b1, g + (k % 16) / 4);
        h[j] = fp8_pair(v >> ((k & 3) * 8));
    }
}
template <int Step, int M, int N>
__device__ __forceinline__ void fp8_tile_step(float (&c)[M][N][4], const unsigned (&a)[M][4],
                                             const unsigned (&b)[N][2]) {
    unsigned ah[M][4], bh[N][2];
#pragma unroll
    for (int m = 0; m < M; ++m) fp8_a<Step>(ah[m], a[m]);
#pragma unroll
    for (int n = 0; n < N; ++n) fp8_b<Step>(bh[n], b[n][0], b[n][1]);
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int n = 0; n < N; ++n) mma_half(c[m][n], ah[m], bh[n][0], bh[n][1]);
}
template <int M, int N>
__device__ __forceinline__ void mma_fp8_tile(float (&c)[M][N][4], const unsigned (&a)[M][4],
                                            const unsigned (&b)[N][2]) {
    fp8_tile_step<0>(c, a, b);
    fp8_tile_step<1>(c, a, b);
}
__device__ __forceinline__ void mma_fp8(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    const unsigned aa[1][4] = {{a[0], a[1], a[2], a[3]}}, bb[1][2] = {{b0, b1}};
    float cc[1][1][4] = {{{c[0], c[1], c[2], c[3]}}};
    mma_fp8_tile(cc, aa, bb);
#pragma unroll
    for (int i = 0; i < 4; ++i) c[i] = cc[0][0][i];
}
// Each k16 step decodes its operands once, before the products that share them.
template <int Step>
__device__ __forceinline__ void fp4_a(unsigned (&h)[4], const unsigned* a, unsigned sa) {
    const int lane = threadIdx.x & 31, g = lane & ~3, t = lane & 3;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int k = Step * 16 + (j / 2) * 8 + t * 2;
        const unsigned v = __shfl_sync(0xffffffffu, a[(k / 32) * 2 + (j & 1)], g + (k % 32) / 8);
        const unsigned sc = __shfl_sync(0xffffffffu, sa, g + (j & 1));
        const float scale = fp8_value((sc >> (Step * 8)) & 255);
        const unsigned codes = v >> ((k & 7) * 4);
        h[j] = bits(__floats2half2_rn(fp4_value(codes & 15) * scale, fp4_value((codes >> 4) & 15) * scale));
    }
}
template <int Step>
__device__ __forceinline__ void fp4_b(unsigned (&h)[2], unsigned b0, unsigned b1, unsigned sb) {
    const int lane = threadIdx.x & 31, g = lane & ~3, t = lane & 3;
    const unsigned sc = __shfl_sync(0xffffffffu, sb, g);
    const float scale = fp8_value((sc >> (Step * 8)) & 255);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int k = Step * 16 + j * 8 + t * 2;
        const unsigned v = __shfl_sync(0xffffffffu, k < 32 ? b0 : b1, g + (k % 32) / 8);
        const unsigned codes = v >> ((k & 7) * 4);
        h[j] = bits(__floats2half2_rn(fp4_value(codes & 15) * scale, fp4_value((codes >> 4) & 15) * scale));
    }
}
template <int Step, int M, int N>
__device__ __forceinline__ void fp4_tile_step(float (&c)[M][N][4], const unsigned (&a)[M][4],
                                             const unsigned (&b)[N][2], const unsigned (&sa)[M],
                                             const unsigned (&sb)[N], int live) {
    unsigned ah[M][4], bh[N][2];
#pragma unroll
    for (int m = 0; m < M; ++m) if (m < live) fp4_a<Step>(ah[m], a[m], sa[m]);
#pragma unroll
    for (int n = 0; n < N; ++n) fp4_b<Step>(bh[n], b[n][0], b[n][1], sb[n]);
#pragma unroll
    for (int m = 0; m < M; ++m)
        if (m < live) {
#pragma unroll
            for (int n = 0; n < N; ++n) mma_half(c[m][n], ah[m], bh[n][0], bh[n][1]);
        }
}
template <int M, int N>
__device__ __forceinline__ void mma_fp4_tile(float (&c)[M][N][4], const unsigned (&a)[M][4],
                                            const unsigned (&b)[N][2], const unsigned (&sa)[M],
                                            const unsigned (&sb)[N], int live = M) {
    fp4_tile_step<0>(c, a, b, sa, sb, live);
    fp4_tile_step<1>(c, a, b, sa, sb, live);
    fp4_tile_step<2>(c, a, b, sa, sb, live);
    fp4_tile_step<3>(c, a, b, sa, sb, live);
}
__device__ __forceinline__ void mma_fp4(float* c, const unsigned* a, unsigned b0, unsigned b1,
                                       unsigned sa, unsigned sb) {
    const unsigned aa[1][4] = {{a[0], a[1], a[2], a[3]}}, bb[1][2] = {{b0, b1}};
    const unsigned as[1] = {sa}, bs[1] = {sb};
    float cc[1][1][4] = {{{c[0], c[1], c[2], c[3]}}};
    mma_fp4_tile(cc, aa, bb, as, bs);
#pragma unroll
    for (int i = 0; i < 4; ++i) c[i] = cc[0][0][i];
}
}  // namespace basalt::kernels::ampere
