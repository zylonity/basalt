#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = basalt::kernels::cpu;

int main() {
    if (!cpu::cpu_avx512_ok()) return 77;
    std::mt19937 rng(86);
    for (int width : {64, 512, 640, 2048, 2560}) {
        const int blocks = width / 64, rows = width == 64 ? 65536 : 37;
        const size_t stride = blocks * cpu::BB;
        std::vector<uint8_t> w(rows * stride);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < blocks; ++b) {
                uint8_t* p = w.data() + r * stride + b * cpu::BB;
                const uint16_t one = 0x3c00;
                std::memcpy(p, &one, 2);
                for (int j = 0; j < 16; ++j) p[2 + j] = width == 64 ? (r >> (8 * (j & 1))) : rng();
            }
        std::array<cpu::ActQ, 8> acts{};
        std::array<const cpu::ActQ*, 8> ap{};
        std::array<std::vector<float>, 8> got, base;
        std::array<float*, 8> gp{}, bp{};
        for (int t = 0; t < 8; ++t) {
            auto& a = acts[t]; a.nchunks = width / 32;
            for (int k = 0; k < width; ++k) a.q[k] = static_cast<int>(rng() % 255) - 127;
            for (int k = 0; k < a.nchunks; ++k) {
                a.scale[k] = 1;
                for (int j = 0; j < 32; ++j) a.sum[k] += a.q[32 * k + j];
                a.hx[k] = static_cast<float>(a.sum[k]);
            }
            ap[t] = &a;
            got[t].resize(rows); base[t].resize(rows);
            gp[t] = got[t].data(); bp[t] = base[t].data();
        }
        for (int nt : {1, 2, 8}) {
            cpu::q2_0_gguf_rows_multi(w.data(), stride, blocks, ap.data(), nt, gp.data(), 0, rows);
            cpu::q2_0_gguf_rows_multi_avx2_base(w.data(), stride, blocks, ap.data(), nt, bp.data(), 0, rows);
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < rows; ++r) {
                    double ref = 0;
                    for (int k = 0; k < width; ++k) {
                        const uint8_t code = w[r * stride + (k / 64) * cpu::BB + 2 + (k % 64) / 4];
                        ref += (static_cast<int>((code >> (2 * (k & 3))) & 3) - 1) * acts[t].q[k];
                    }
                    if (got[t][r] != ref || base[t][r] != ref) {
                        std::fprintf(stderr, "Q2 rows: width=%d nt=%d row=%d token=%d got=%g avx2=%g ref=%g\n",
                                     width, nt, r, t, got[t][r], base[t][r], ref);
                        return 1;
                    }
                }
        }
    }
    std::puts("Q2 rows: exhaustive packed pairs and model widths match AVX2 and double reference exactly");
}
