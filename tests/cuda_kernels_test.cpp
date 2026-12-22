#include <gtest/gtest.h>

#include <limits>
#include <tuple>
#include <vector>

#include "cuda_emulation.h"
#include "linear_check.h"
#include "tensorforge/tensor.h"

// After the emulation, which defines the CUDA keywords that the kernels use.
#include "cuda/linear_kernels.h"

namespace tensorforge::cuda {
namespace {

using testing_support::expect_linear;
using testing_support::random_values;

unsigned blocks(int size, int per_block) {
  return static_cast<unsigned>((size + per_block - 1) / per_block);
}

struct Problem {
  int rows, in_dim, out_dim;
  Tensor x = make_host_tensor(DType::kF32, {rows, in_dim});
  Tensor w = make_host_tensor(DType::kF32, {out_dim, in_dim});
  std::vector<float> out = std::vector<float>(static_cast<std::size_t>(rows * out_dim),
                                              std::numeric_limits<float>::quiet_NaN());

  Problem(int rows_, int in_dim_, int out_dim_) : rows(rows_), in_dim(in_dim_), out_dim(out_dim_) {
    std::ranges::copy(random_values(x.size(), 1), x.host<float>().begin());
    std::ranges::copy(random_values(w.size(), 2), w.host<float>().begin());
  }

  template <typename Kernel>
  void run(Index grid, int threads, Kernel kernel) {
    emulation::misaligned_loads = 0;
    const float* x_data = x.host<const float>().data();
    const float* w_data = w.host<const float>().data();
    emulation::launch(grid, threads,
                      [&] { kernel(x_data, w_data, out.data(), rows, in_dim, out_dim); });
    EXPECT_EQ(emulation::misaligned_loads, 0);
    expect_linear(x_data, w_data, out.data(), rows, in_dim, out_dim);
  }

  template <int kRows, int kColumns, bool kVector>
  void run_tiled() {
    run({blocks(out_dim, kColumns), blocks(rows, kRows)}, kTiledThreads<kRows, kColumns>,
        linear_tiled<kRows, kColumns, kVector>);
  }
};

class EmulatedLinearTest : public testing::TestWithParam<std::tuple<int, int, int>> {
 protected:
  Problem problem() const {
    const auto [rows, in_dim, out_dim] = GetParam();
    return {rows, in_dim, out_dim};
  }
  bool vector() const { return std::get<1>(GetParam()) % 4 == 0; }
};

TEST_P(EmulatedLinearTest, Naive) {
  Problem p = problem();
  p.run({blocks(p.rows * p.out_dim, kNaiveThreads), 1}, kNaiveThreads, linear_naive);
}

TEST_P(EmulatedLinearTest, Dot) {
  Problem p = problem();
  const Index grid = {blocks(p.out_dim, kDotWarps), blocks(p.rows, kDotRows)};
  p.run(grid, kDotThreads, linear_dot<false>);
  if (vector()) p.run(grid, kDotThreads, linear_dot<true>);
}

TEST_P(EmulatedLinearTest, Tiled) {
  Problem p = problem();
  p.run_tiled<32, 128, false>();
  if (!vector()) return;
  p.run_tiled<32, 128, true>();
  p.run_tiled<64, 128, true>();
  p.run_tiled<128, 128, true>();
}

// Sizes sit on both sides of the warp, register tile, block and depth sizes.
INSTANTIATE_TEST_SUITE_P(Sizes, EmulatedLinearTest,
                         testing::Values(std::tuple{1, 1, 1}, std::tuple{3, 15, 9},
                                         std::tuple{4, 16, 8}, std::tuple{5, 36, 130},
                                         std::tuple{33, 132, 129}, std::tuple{65, 20, 7},
                                         std::tuple{130, 17, 40}));

}  // namespace
}  // namespace tensorforge::cuda
