#pragma once

// Helpers for kernel source. Include cuda/device.h first, or tests/cuda_emulation.h to run the
// kernels on the host.
namespace tensorforge::cuda {

inline constexpr int kWarpSize = 32;

// Adds up one value per thread of a warp. Every thread gets the total, and since each step adds the
// same two numbers on both sides, all threads get the same bits.
__device__ float warp_sum(float value) {
  for (int distance = kWarpSize / 2; distance > 0; distance /= 2) {
    value += __shfl_xor_sync(0xffffffffu, value, distance);
  }
  return value;
}

}  // namespace tensorforge::cuda
