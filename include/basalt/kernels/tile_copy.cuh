#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels::tile_copy {

// Geometry carried by value with the kernel, including the shared-memory swizzle.
struct alignas(64) Map {
    unsigned char* base;
    uint64_t dims[4], strides[4];
    uint32_t box[4], element, swizzle, rank;
};
static_assert(sizeof(Map) == sizeof(CUtensorMap));

inline CUresult encode(CUtensorMap* out, CUtensorMapDataType type, cuuint32_t rank, void* base,
                       const cuuint64_t* dims, const cuuint64_t* strides, const cuuint32_t* box,
                       const cuuint32_t* steps, CUtensorMapInterleave interleave, CUtensorMapSwizzle swizzle,
                       CUtensorMapL2promotion, CUtensorMapFloatOOBfill) {
    if (rank < 2 || rank > 4 || interleave != CU_TENSOR_MAP_INTERLEAVE_NONE) return CUDA_ERROR_INVALID_VALUE;
    const unsigned elem = type == CU_TENSOR_MAP_DATA_TYPE_UINT8 ? 1 :
                          (type == CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 || type == CU_TENSOR_MAP_DATA_TYPE_FLOAT16 ||
                           type == CU_TENSOR_MAP_DATA_TYPE_UINT16) ? 2 :
                          (type == CU_TENSOR_MAP_DATA_TYPE_UINT32 || type == CU_TENSOR_MAP_DATA_TYPE_FLOAT32) ? 4 :
                          type == CU_TENSOR_MAP_DATA_TYPE_UINT64 ? 8 : 0;
    if (!elem) return CUDA_ERROR_INVALID_VALUE;
    Map m{};
    m.base = static_cast<unsigned char*>(base); m.element = elem; m.rank = rank;
    m.strides[0] = elem;
    for (unsigned i = 0; i < rank; ++i) {
        if (steps[i] != 1) return CUDA_ERROR_INVALID_VALUE;
        m.dims[i] = dims[i]; m.box[i] = box[i];
        if (i) m.strides[i] = strides[i - 1];
    }
    m.swizzle = swizzle == CU_TENSOR_MAP_SWIZZLE_128B ? 0x70 :
                swizzle == CU_TENSOR_MAP_SWIZZLE_64B ? 0x30 :
                swizzle == CU_TENSOR_MAP_SWIZZLE_32B ? 0x10 : 0;
    *reinterpret_cast<Map*>(out) = m;
    return CUDA_SUCCESS;
}

// Each producer warp has one issuer. Copies finish before the barrier's arrival.
struct Transaction { unsigned bytes, arrive; };
__device__ __forceinline__ Transaction& transaction() {
    __shared__ Transaction state[32];
    return state[threadIdx.x >> 5];
}
__device__ __forceinline__ void expect(unsigned bytes, bool arrive = true) {
    const unsigned mask = __activemask();
    if ((threadIdx.x & 31) == __ffs(mask) - 1) {
        transaction().bytes = bytes;
        transaction().arrive = arrive;
    }
    __syncwarp(mask);
}
template <class B> __device__ __forceinline__ void complete(B* bar, unsigned bytes) {
    __threadfence_block();
    if (atomicSub(&transaction().bytes, bytes) == bytes && transaction().arrive) {
        const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(bar));
        asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(addr) : "memory");
    }
}
__device__ __forceinline__ void bulk(unsigned dst, const void* src, unsigned bytes, unsigned bar) {
    auto* d = reinterpret_cast<uint4*>(__cvta_shared_to_generic(dst));
    const auto* s = static_cast<const uint4*>(src);
    for (unsigned i = 0; i < bytes / 16; ++i) d[i] = s[i];
    complete(reinterpret_cast<uint64_t*>(__cvta_shared_to_generic(bar)), bytes);
}

__device__ __forceinline__ unsigned offset(const Map& m, unsigned linear) {
    return linear ^ ((linear >> 3) & m.swizzle);
}
template <class M, class B>
__device__ __forceinline__ void load(void* dst, const M* descriptor, int c0, int c1, B* bar, int c2 = 0, int c3 = 0) {
    const auto& m = *reinterpret_cast<const Map*>(descriptor);
    auto* d = static_cast<unsigned char*>(dst);
    const int coord[4] = {c0, c1, c2, c3};
    unsigned bytes = m.element;
    for (unsigned i = 0; i < m.rank; ++i) bytes *= m.box[i];
    const unsigned mask = __activemask();
    const unsigned lane = threadIdx.x & 31, lanes = __popc(mask);
    const unsigned first = __ffs(mask) - 1, rank = __popc(mask & ((1u << lane) - 1));
    for (unsigned linear = 16 * rank; linear < bytes; linear += 16 * lanes) {
        uint4 v{};
        if ((m.box[0] * m.element) % 16 == 0) {
            unsigned index = linear / m.element;
            uint64_t global = 0;
            bool valid = true;
            for (unsigned dim = 0; dim < m.rank; ++dim) {
                const int64_t c = static_cast<int64_t>(coord[dim]) + index % m.box[dim];
                index /= m.box[dim];
                valid &= c >= 0 && c + (dim == 0 ? 16 / m.element : 1) <= static_cast<int64_t>(m.dims[dim]);
                global += c * m.strides[dim];
            }
            if (valid) v = *reinterpret_cast<const uint4*>(m.base + global);
            else {
                auto* b = reinterpret_cast<unsigned char*>(&v);
                for (unsigned j = 0; j < 16; ++j) {
                    unsigned ix = (linear + j) / m.element;
                    uint64_t off = (linear + j) % m.element;
                    bool ok = true;
                    for (unsigned dim = 0; dim < m.rank; ++dim) {
                        const int64_t c = static_cast<int64_t>(coord[dim]) + ix % m.box[dim];
                        ix /= m.box[dim];
                        ok &= c >= 0 && c < static_cast<int64_t>(m.dims[dim]);
                        off += c * m.strides[dim];
                    }
                    if (ok) b[j] = m.base[off];
                }
            }
        } else {
            auto* b = reinterpret_cast<unsigned char*>(&v);
            for (unsigned j = 0; j < 16; ++j) {
                unsigned ix = (linear + j) / m.element;
                uint64_t off = (linear + j) % m.element;
                bool ok = true;
                for (unsigned dim = 0; dim < m.rank; ++dim) {
                    const int64_t c = static_cast<int64_t>(coord[dim]) + ix % m.box[dim];
                    ix /= m.box[dim];
                    ok &= c >= 0 && c < static_cast<int64_t>(m.dims[dim]);
                    off += c * m.strides[dim];
                }
                if (ok) b[j] = m.base[off];
            }
        }
        *reinterpret_cast<uint4*>(d + offset(m, linear)) = v;
    }
    __syncwarp(mask);
    if (lane == first) complete(bar, bytes);
}
template <class M>
__device__ __forceinline__ void store(const M* descriptor, int col, int row, const void* src) {
    const auto& m = *reinterpret_cast<const Map*>(descriptor);
    const auto* s = static_cast<const unsigned char*>(src);
    const unsigned row_bytes = m.box[0] * m.element, bytes = row_bytes * m.box[1];
    const unsigned mask = __activemask(), lane = threadIdx.x & 31, lanes = __popc(mask);
    const unsigned rank = __popc(mask & ((1u << lane) - 1));
    for (unsigned linear = 16 * rank; linear < bytes; linear += 16 * lanes) {
        const unsigned r = linear / row_bytes, c = linear % row_bytes;
        const int64_t gr = static_cast<int64_t>(row) + r, gc = static_cast<int64_t>(col) * m.element + c;
        if (row_bytes % 16 == 0 && gr >= 0 && gr < static_cast<int64_t>(m.dims[1]) &&
            gc >= 0 && gc + 16 <= m.dims[0] * m.element) {
            *reinterpret_cast<uint4*>(m.base + gr * m.strides[1] + gc) =
                *reinterpret_cast<const uint4*>(s + offset(m, linear));
        } else {
            for (unsigned j = 0; j < 16 && linear + j < bytes; ++j) {
                const unsigned rr = (linear + j) / row_bytes, cc = (linear + j) % row_bytes;
                const int64_t y = static_cast<int64_t>(row) + rr, x = static_cast<int64_t>(col) * m.element + cc;
                if (y >= 0 && y < static_cast<int64_t>(m.dims[1]) && x >= 0 && x < m.dims[0] * m.element)
                    m.base[y * m.strides[1] + x] = s[offset(m, linear + j)];
            }
        }
    }
    __syncwarp(mask);
}
}  // namespace basalt::kernels::tile_copy
