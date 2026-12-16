// include/basalt/core/cuda_cc.hpp - the one compute capability this build's kernels are compiled for.
//
// The build sets BASALT_CUDA_CC from cmake/target_arch.cmake.
#pragma once

#include <string>

#ifndef BASALT_CUDA_CC
#define BASALT_CUDA_CC 86
#endif

namespace basalt::core {

inline constexpr int kCudaCC = BASALT_CUDA_CC;          ///< 86
inline constexpr int kCudaCCMajor = kCudaCC / 10;
inline constexpr int kCudaCCMinor = kCudaCC % 10;

/// Whether a card of compute capability major.minor runs this build's main kernels.
inline constexpr bool cuda_cc_is_ours(int major, int minor) { return major == kCudaCCMajor && minor == kCudaCCMinor; }

/// Compute capability for messages.
inline std::string cuda_cc_name() { return "sm_" + std::to_string(kCudaCC); }
/// Dotted compute capability for messages.
inline std::string cuda_cc_dotted() { return std::to_string(kCudaCCMajor) + "." + std::to_string(kCudaCCMinor); }

/// This fork has no packages for a different compute capability.
inline std::string cuda_cc_package_hint(int, int, int) {

    return {};
}

}  // namespace basalt::core
