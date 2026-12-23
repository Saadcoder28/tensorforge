#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <span>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "backend_check.h"
#include "cuda_emulation.h"
#include "tensorforge/tensor.h"

// After the emulation, which defines the CUDA keywords that the kernels use.
#include "cuda/operations.h"

namespace tensorforge::cuda {
namespace {

using testing_support::expect_linear;
using testing_support::random_values;

class EmulatedLinearTest : public testing::TestWithParam<std::tuple<int, int, int>> {};

// `offset` shifts both operands away from the alignment that 128-bit loads need.
void check_linear(LinearKernel kernel, std::tuple<int, int, int> size, std::int64_t offset) {
  const auto [rows, in_dim, out_dim] = size;
  const auto operand = [&](std::int64_t count, unsigned seed) {
    const Tensor storage = make_host_tensor(DType::kF32, {offset + count});
    std::ranges::copy(random_values(offset + count, seed), storage.host<float>().begin());
    return storage;
  };
  const Tensor x = operand(static_cast<std::int64_t>(rows) * in_dim, 1);
  const Tensor w = operand(static_cast<std::int64_t>(out_dim) * in_dim, 2);
  std::vector<float> out(static_cast<std::size_t>(rows * out_dim),
                         std::numeric_limits<float>::quiet_NaN());
  const LinearArguments arguments{x.host<float>().data() + offset,
                                  w.host<float>().data() + offset,
                                  out.data(),
                                  rows,
                                  in_dim,
                                  out_dim};
  EXPECT_EQ(can_load_vectors(arguments), offset == 0 && in_dim % 4 == 0);
  emulation::misaligned_loads = 0;
  launch_linear(emulation::Launch{}, kernel, arguments);
  EXPECT_EQ(emulation::misaligned_loads, 0);
  expect_linear(arguments.x, arguments.w, out.data(), rows, in_dim, out_dim);
}

TEST_P(EmulatedLinearTest, Naive) { check_linear(LinearKernel::kNaive, GetParam(), 0); }

TEST_P(EmulatedLinearTest, Dot) {
  check_linear(LinearKernel::kDot, GetParam(), 0);
  check_linear(LinearKernel::kDot, GetParam(), 1);
}

TEST_P(EmulatedLinearTest, Tiled) {
  check_linear(LinearKernel::kTiled32, GetParam(), 0);
  check_linear(LinearKernel::kTiled64, GetParam(), 0);
  check_linear(LinearKernel::kTiled64, GetParam(), 1);
  check_linear(LinearKernel::kTiled128, GetParam(), 0);
}

// Sizes sit on both sides of the warp, register tile, block and depth sizes.
INSTANTIATE_TEST_SUITE_P(Sizes, EmulatedLinearTest,
                         testing::Values(std::tuple{1, 1, 1}, std::tuple{3, 15, 9},
                                         std::tuple{4, 16, 8}, std::tuple{5, 36, 130},
                                         std::tuple{33, 132, 129}, std::tuple{65, 20, 7},
                                         std::tuple{130, 17, 40}));

// The CUDA backend with its kernels running on the host. Memory is host memory.
class EmulatedBackend final : public Backend {
 public:
  DeviceType device() const override { return DeviceType::kCpu; }
  Tensor allocate(DType dtype, Shape shape) override {
    return make_host_tensor(dtype, std::move(shape));
  }
  std::span<const std::string_view> variants(Op op) const override {
    static constexpr std::string_view kAttention[] = {"mixed", "online", "tiled"};
    if (op == Op::kAttention) return kAttention;
    static constexpr std::string_view kNames[] = {"emulated"};
    return kNames;
  }

 private:
  static float* data(const Tensor& tensor) { return tensor.host<float>().data(); }
  static int dim(const Tensor& tensor, std::size_t axis) {
    return static_cast<int>(tensor.dim(axis));
  }

  void run_copy_from_host(const Tensor& host, const Tensor& destination) override {
    std::memcpy(destination.raw(), host.raw(), host.bytes());
  }
  void run_copy_to_host(const Tensor& source, const Tensor& host) override {
    std::memcpy(host.raw(), source.raw(), source.bytes());
  }
  void run_gather_rows(const Tensor& source, std::span<const std::int32_t> rows,
                       const Tensor& out) override {
    const int count = static_cast<int>(rows.size());
    launch_copy_rows(launch_, {false, data(source), rows.data(), data(out), count,
                               static_cast<int>(out.size()) / count});
  }
  void run_scatter_rows(const Tensor& source, std::span<const std::int32_t> rows,
                        const Tensor& destination) override {
    const int count = static_cast<int>(rows.size());
    launch_copy_rows(launch_, {true, data(source), rows.data(), data(destination), count,
                               static_cast<int>(source.size()) / count});
  }
  void run_linear(const Tensor& x, const Tensor& weight, const Tensor& out) override {
    launch_linear(launch_, LinearKernel::kTiled32,
                  {data(x), data(weight), data(out), dim(x, 0), dim(x, 1), dim(weight, 0)});
  }
  void run_rms_norm(const Tensor& x, const Tensor& weight, float eps, const Tensor& out) override {
    launch_rms_norm(launch_, {data(x), data(weight), data(out), dim(x, 0), dim(x, 1), eps});
  }
  void run_apply_rope(const Tensor& x, const Tensor& cos, const Tensor& sin,
                      std::span<const std::int32_t> positions) override {
    launch_rope(launch_, {data(x), data(cos), data(sin), positions.data(), dim(x, 0), dim(x, 1),
                          dim(x, 2) / 2});
  }
  void run_attention(const Tensor& q, const Tensor& k, const Tensor& v, const AttentionBatch& batch,
                     const Tensor& out) override {
    const AttentionLayout layout = attention_layout(
        static_cast<AttentionKernel>(variant_index(Op::kAttention)), batch, q.dim(2));
    launch_attention(launch_, {data(q), data(k), data(v), data(out), layout.data.data(),
                               layout.tiled, layout.online, static_cast<int>(batch.block_tokens),
                               dim(q, 1), dim(k, 1), dim(q, 2)});
  }
  void run_gated_silu(const Tensor& gate, const Tensor& up, const Tensor& out) override {
    launch_gated_silu(launch_, data(gate), data(up), data(out), out.size());
  }
  void run_add(const Tensor& target, const Tensor& value) override {
    launch_add(launch_, data(target), data(value), target.size());
  }

  emulation::Launch launch_;
};

class EmulatedBackendTest : public testing::Test {
 protected:
  EmulatedBackend backend_;
};

TEST_F(EmulatedBackendTest, RowCopies) { testing_support::check_row_copies(backend_); }
TEST_F(EmulatedBackendTest, Elementwise) { testing_support::check_elementwise(backend_); }
TEST_F(EmulatedBackendTest, RmsNorm) { testing_support::check_rms_norm(backend_); }
TEST_F(EmulatedBackendTest, Rope) { testing_support::check_rope(backend_); }
TEST_F(EmulatedBackendTest, Attention) { testing_support::check_attention(backend_); }
TEST_F(EmulatedBackendTest, AttentionAfterNan) {
  testing_support::check_attention_after_nan(backend_);
}
TEST_F(EmulatedBackendTest, RefusesQuantizedWeights) {
  const std::filesystem::path model = std::filesystem::path(TENSORFORGE_FIXTURE_DIR) / "tiny_llama";
  EXPECT_THROW(LlamaModel::load(model, backend_, WeightFormat::kInt8), Error);
}
TEST_F(EmulatedBackendTest, TinyLlama) { testing_support::check_tiny_llama(backend_); }

TEST(AttentionLayoutTest, ListsRowsAndThenBlocks) {
  const std::vector<std::int32_t> a = {4, 2, 9};  // The last block is reserved but unused.
  const std::vector<std::int32_t> b = {7};
  const std::vector<AttentionSequence> sequences = {{2, 6, a}, {1, 1, b}};
  const AttentionLayout layout = attention_layout(AttentionKernel::kMixed, {sequences, 4}, 64);
  EXPECT_EQ(layout.tiled, 0);
  EXPECT_EQ(layout.online, 3);
  EXPECT_EQ(layout.data, (std::vector<std::int32_t>{0, 1, 0, 5, 1, 1, 0, 6, 2, 1, 2, 1, 4, 2, 7}));
}

TEST(AttentionLayoutTest, TilesLongPrompts) {
  const std::vector<std::int32_t> blocks = {3, 5};
  const std::vector<AttentionSequence> sequences = {{1, 100, blocks}, {41, 50, blocks}};
  const auto counts = [&](AttentionKernel kernel, std::int64_t head_dim) {
    const AttentionLayout layout = attention_layout(kernel, {sequences, 64}, head_dim);
    return std::pair(layout.tiled, layout.online);
  };
  EXPECT_EQ(counts(AttentionKernel::kMixed, 128), std::pair(2, 1));
  EXPECT_EQ(counts(AttentionKernel::kMixed, 129), std::pair(0, 42));
  EXPECT_EQ(counts(AttentionKernel::kOnline, 64), std::pair(0, 42));
  EXPECT_EQ(counts(AttentionKernel::kTiled, 64), std::pair(3, 0));
  // Two tiles, the decoding row, and the blocks that are in use.
  EXPECT_EQ(attention_layout(AttentionKernel::kMixed, {sequences, 64}, 64).data,
            (std::vector<std::int32_t>{1, 32, 2, 10, 33, 9, 2, 42, 0, 1, 0, 100, 3, 5, 3}));
}

}  // namespace
}  // namespace tensorforge::cuda
