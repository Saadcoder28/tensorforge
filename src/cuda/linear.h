#pragma once

#include <cuda_runtime.h>

namespace tensorforge::cuda {

enum class LinearKernel { kTiled64, kTiled32, kTiled128, kDot, kNaive };

struct LinearArguments {
  const float* x;
  const float* w;
  float* out;
  int rows;
  int in_dim;
  int out_dim;
};

// Queues one of the kernels in linear_kernels.h on `stream`. The sizes must be positive.
void launch_linear(LinearKernel kernel, const LinearArguments& arguments, cudaStream_t stream);

}  // namespace tensorforge::cuda
