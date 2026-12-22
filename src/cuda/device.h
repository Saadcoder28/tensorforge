#pragma once

// What the kernels need beyond the CUDA language itself. tests/cuda_emulation.h provides the same
// functions for the host, so that kernel source can also run without a GPU.
#include <cuda_runtime.h>

namespace tensorforge::cuda {

// Reads four floats with one 128-bit instruction. The address must be a multiple of 16 bytes.
__device__ __forceinline__ float4 load4(const float* address) {
  return *reinterpret_cast<const float4*>(address);
}

}  // namespace tensorforge::cuda
