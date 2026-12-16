#include "basalt/kernels/ampere_mma.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace am = basalt::kernels::ampere;

__global__ void products(const unsigned char* a, const unsigned char* b,
                         const unsigned char* sa, const unsigned char* sb, float* out, bool fp4) {
    const int lane = threadIdx.x, g = lane / 4, t = lane % 4;
    float c[4] = {};
    if (fp4) {
        unsigned af[2][4] = {}, bf[2][2] = {}, as[2] = {}, bs[2] = {};
        float tile[2][2][4] = {};
        for (int m = 0; m < 2; ++m) {
            for (int j = 0; j < 4; ++j)
                for (int k = 0; k < 8; ++k)
                    af[m][j] |= unsigned(a[(16 * m + g + (j % 2) * 8) * 64 + (j / 2) * 32 + t * 8 + k]) << (k * 4);
            for (int k = 0; k < 4; ++k) as[m] |= unsigned(sa[(16 * m + g + (t % 2) * 8) * 4 + k]) << (k * 8);
        }
        for (int n = 0; n < 2; ++n) {
            for (int j = 0; j < 2; ++j)
                for (int k = 0; k < 8; ++k) bf[n][j] |= unsigned(b[(8 * n + g) * 64 + j * 32 + t * 8 + k]) << (k * 4);
            for (int k = 0; k < 4; ++k) bs[n] |= unsigned(sb[(8 * n + g) * 4 + k]) << (k * 8);
        }
        am::mma_fp4_tile(tile, af, bf, as, bs);
        for (int m = 0; m < 2; ++m)
            for (int n = 0; n < 2; ++n) {
                const int row = 16 * m + g, col = 8 * n + 2 * t;
                out[row * 16 + col] = tile[m][n][0]; out[row * 16 + col + 1] = tile[m][n][1];
                out[(row + 8) * 16 + col] = tile[m][n][2]; out[(row + 8) * 16 + col + 1] = tile[m][n][3];
            }
        return;
    } else {
        for (int step = 0; step < 2; ++step) {
            unsigned af[4] = {}, bf[2] = {};
            for (int j = 0; j < 4; ++j)
                for (int k = 0; k < 4; ++k)
                    af[j] |= unsigned(a[(g + (j % 2) * 8) * 64 + step * 32 + (j / 2) * 16 + t * 4 + k]) << (k * 8);
            for (int j = 0; j < 2; ++j)
                for (int k = 0; k < 4; ++k)
                    bf[j] |= unsigned(b[g * 64 + step * 32 + j * 16 + t * 4 + k]) << (k * 8);
            am::mma_fp8(c, af, bf[0], bf[1]);
        }
    }
    out[g * 8 + 2 * t] = c[0]; out[g * 8 + 2 * t + 1] = c[1];
    out[(g + 8) * 8 + 2 * t] = c[2]; out[(g + 8) * 8 + 2 * t + 1] = c[3];
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    std::mt19937 rng(86);
    const float fp4_values[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (bool fp4 : {false, true}) {
        const int M = fp4 ? 32 : 16, N = fp4 ? 16 : 8;
        std::vector<unsigned char> a(M * 64), b(N * 64), sa(M * 4), sb(N * 4);
        std::vector<float> got(M * N);
        for (auto& x : a) x = fp4 ? rng() % 16 : (0x30 + rng() % 24) | ((rng() & 1) << 7);
        for (auto& x : b) x = fp4 ? rng() % 16 : (0x30 + rng() % 24) | ((rng() & 1) << 7);
        for (auto& x : sa) x = 0x30 + rng() % 24;
        for (auto& x : sb) x = 0x30 + rng() % 24;
        unsigned char *da, *db, *dsa, *dsb;
        float* dout;
        if (cudaMalloc(&da, a.size()) != cudaSuccess || cudaMalloc(&db, b.size()) != cudaSuccess ||
            cudaMalloc(&dsa, sa.size()) != cudaSuccess || cudaMalloc(&dsb, sb.size()) != cudaSuccess ||
            cudaMalloc(&dout, got.size() * sizeof(float)) != cudaSuccess) return 1;
        cudaMemcpy(da, a.data(), a.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(db, b.data(), b.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dsa, sa.data(), sa.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dsb, sb.data(), sb.size(), cudaMemcpyHostToDevice);
        products<<<1, 32>>>(da, db, dsa, dsb, dout, fp4);
        if (cudaMemcpy(got.data(), dout, got.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
        auto e4m3 = [](unsigned char code) {
            __nv_fp8_e4m3 x; x.__x = code;
            return static_cast<float>(x);
        };
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double ref = 0;
                for (int k = 0; k < 64; ++k) {
                    const unsigned ac = a[m * 64 + k], bc = b[n * 64 + k];
                    const double av = fp4 ? (ac & 8 ? -1 : 1) * fp4_values[ac & 7] * e4m3(sa[m * 4 + k / 16]) : e4m3(ac);
                    const double bv = fp4 ? (bc & 8 ? -1 : 1) * fp4_values[bc & 7] * e4m3(sb[n * 4 + k / 16]) : e4m3(bc);
                    ref += av * bv;
                }
                if (std::abs(got[m * N + n] - ref) > 1e-4 * std::max(1., std::abs(ref))) {
                    std::fprintf(stderr, "fp%d m=%d n=%d got=%g ref=%g\n", fp4 ? 4 : 8, m, n, got[m * N + n], ref);
                    return 1;
                }
            }
        cudaFree(da); cudaFree(db); cudaFree(dsa); cudaFree(dsb); cudaFree(dout);
    }
    std::puts("narrow MMA fragments match double references");
}
