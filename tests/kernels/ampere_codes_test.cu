#include "basalt/kernels/ampere_mma.cuh"
#include <cstdio>
#include <cuda_fp4.h>
#include <cstring>
#include <random>

namespace am = basalt::kernels::ampere;
int main() {
    const float values[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (unsigned code = 0; code < 256; ++code) {
        const unsigned ref = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E4M3).x;
        if (am::fp8_half(code) != ref) {
            std::fprintf(stderr, "E4M3 code %u: got %04x ref %04x\n", code, am::fp8_half(code), ref);
            return 1;
        }
    }
    for (unsigned code = 0; code < 16; ++code) {
        const __half_raw ref = __float2half_rn((code & 8 ? -1.f : 1.f) * values[code & 7]);
        if (am::fp4_half(code) != ref.x) return 1;
    }
    for (unsigned codes = 0; codes < 65536; ++codes) {
        const __half2_raw ref = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(codes), __NV_E4M3);
        const unsigned expected = unsigned(ref.x) | (unsigned(ref.y) << 16);
        if (am::fp8_pair(codes) != expected) return 1;
    }
    std::mt19937 rng(86);
    for (unsigned i = 0; i < 1000000; ++i) {
        unsigned bits = rng();
        float x;
        std::memcpy(&x, &bits, sizeof x);
        const auto ref = __nv_cvt_float_to_fp4(x, __NV_E2M1, cudaRoundNearest);
        if (am::quant_fp4(x) != ref) {
            std::fprintf(stderr, "FP4 quantization bits %08x: got %u ref %u\n", bits, am::quant_fp4(x), unsigned(ref));
            return 1;
        }
    }
    std::puts("E4M3 and E2M1 conversion: all codes and packed E4M3 pairs match the CUDA scalar reference exactly");
}
