#include <cstdint>

#include "cuda/device.h"
#include "cuda/linear.h"
#include "cuda/linear_kernels.h"

namespace tensorforge::cuda {
namespace {

unsigned blocks(std::int64_t size, int per_block) {
  return static_cast<unsigned>((size + per_block - 1) / per_block);
}

bool can_load_vectors(const LinearArguments& a) {
  const auto aligned = [](const float* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; };
  return a.in_dim % 4 == 0 && aligned(a.x) && aligned(a.w);
}

template <int kRows, int kColumns>
void launch_tiled(const LinearArguments& a, cudaStream_t stream) {
  const dim3 grid(blocks(a.out_dim, kColumns), blocks(a.rows, kRows));
  constexpr int kThreads = kTiledThreads<kRows, kColumns>;
  if (can_load_vectors(a)) {
    linear_tiled<kRows, kColumns, true>
        <<<grid, kThreads, 0, stream>>>(a.x, a.w, a.out, a.rows, a.in_dim, a.out_dim);
  } else {
    linear_tiled<kRows, kColumns, false>
        <<<grid, kThreads, 0, stream>>>(a.x, a.w, a.out, a.rows, a.in_dim, a.out_dim);
  }
}

void launch_dot(const LinearArguments& a, cudaStream_t stream) {
  const dim3 grid(blocks(a.out_dim, kDotWarps), blocks(a.rows, kDotRows));
  if (can_load_vectors(a)) {
    linear_dot<true>
        <<<grid, kDotThreads, 0, stream>>>(a.x, a.w, a.out, a.rows, a.in_dim, a.out_dim);
  } else {
    linear_dot<false>
        <<<grid, kDotThreads, 0, stream>>>(a.x, a.w, a.out, a.rows, a.in_dim, a.out_dim);
  }
}

void launch_naive(const LinearArguments& a, cudaStream_t stream) {
  const dim3 grid(blocks(static_cast<std::int64_t>(a.rows) * a.out_dim, kNaiveThreads));
  linear_naive<<<grid, kNaiveThreads, 0, stream>>>(a.x, a.w, a.out, a.rows, a.in_dim, a.out_dim);
}

}  // namespace

void launch_linear(LinearKernel kernel, const LinearArguments& arguments, cudaStream_t stream) {
  switch (kernel) {
    case LinearKernel::kTiled64:
      return launch_tiled<64, 128>(arguments, stream);
    case LinearKernel::kTiled32:
      return launch_tiled<32, 128>(arguments, stream);
    case LinearKernel::kTiled128:
      return launch_tiled<128, 128>(arguments, stream);
    case LinearKernel::kDot:
      return launch_dot(arguments, stream);
    case LinearKernel::kNaive:
      return launch_naive(arguments, stream);
  }
}

}  // namespace tensorforge::cuda
