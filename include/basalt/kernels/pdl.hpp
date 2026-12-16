#pragma once

namespace basalt::kernels {

inline constexpr bool pdl_requested() { return false; }
inline constexpr bool pdl2_requested() { return false; }
struct PdlState {
    bool on = false;
    int plain = 0;
};
inline PdlState& pdl_state() {
    thread_local PdlState state;
    return state;
}
inline long& pdl_count() {
    thread_local long count = 0;
    return count;
}

// Launches on the stream are ordered; a scope needs no scheduling state.
class PdlScope {
public:
    explicit PdlScope(bool, bool = false) {}
    PdlScope(const PdlScope&) = delete;
    PdlScope& operator=(const PdlScope&) = delete;
};

}  // namespace basalt::kernels

#if defined(__CUDACC__)
#include <cuda_runtime.h>

namespace basalt::kernels {

__device__ __forceinline__ void pdl_wait() {}
__device__ __forceinline__ void pdl_launch_dependents() {}
inline bool pdl_kernel_ok(const void*) { return false; }
inline bool pdl_launch_wanted() { return false; }
inline bool pdl_will_launch(const void*) { return false; }
inline bool pdl_consume_plain() { return false; }

template <typename... KArgs, typename... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                       Args... args) {
    kernel<<<grid, block, smem, stream>>>(args...);
}

}  // namespace basalt::kernels
#endif
