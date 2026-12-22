#include "tensorforge/cuda/cuda_backend.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <string>
#include <tuple>

#include "backend_check.h"

// These tests need a GPU, and skip themselves without one.
namespace tensorforge::cuda {
namespace {

using testing_support::expect_linear;
using testing_support::random_tensor;

class CudaBackendTest : public testing::Test {
 protected:
  void SetUp() override {
    if (device_count() == 0) GTEST_SKIP() << "no GPU";
  }
};

class CudaLinearTest : public CudaBackendTest,
                       public testing::WithParamInterface<std::tuple<int, int, int>> {};

TEST_F(CudaBackendTest, CopiesThereAndBack) {
  CudaBackend backend;
  const Tensor sent = random_tensor({3, 5}, 1);
  const Tensor received = make_host_tensor(DType::kF32, {3, 5});
  backend.copy_to_host(backend.upload(sent), received);
  EXPECT_TRUE(std::ranges::equal(sent.host<float>(), received.host<float>()));
}

TEST_F(CudaBackendTest, TensorsMayOutliveTheBackend) {
  Tensor tensor;
  {
    CudaBackend backend;
    tensor = backend.allocate(DType::kF32, {1024});
  }
  EXPECT_NO_THROW(tensor = Tensor());
}

TEST_P(CudaLinearTest, EveryVariantIsWithinTheErrorBound) {
  const auto [rows, in_dim, out_dim] = GetParam();
  CudaBackend backend;
  const Tensor x = random_tensor({rows, in_dim}, 1);
  const Tensor w = random_tensor({out_dim, in_dim}, 2);
  const Tensor device_x = backend.upload(x);
  const Tensor device_w = backend.upload(w);
  const Tensor out = make_host_tensor(DType::kF32, {rows, out_dim});
  for (std::string_view variant : backend.variants(Op::kLinear)) {
    SCOPED_TRACE(std::string(variant));
    std::ranges::fill(out.host<float>(), std::numeric_limits<float>::quiet_NaN());
    const Tensor device_out = backend.upload(out);
    backend.select_variant(Op::kLinear, variant);
    backend.linear(device_x, device_w, device_out);
    backend.copy_to_host(device_out, out);
    expect_linear(x.host<float>().data(), w.host<float>().data(), out.host<float>().data(), rows,
                  in_dim, out_dim);
  }
}

INSTANTIATE_TEST_SUITE_P(Sizes, CudaLinearTest,
                         testing::Values(std::tuple{1, 1, 1}, std::tuple{3, 15, 9},
                                         std::tuple{5, 36, 130}, std::tuple{65, 20, 7},
                                         std::tuple{1, 576, 1536}, std::tuple{130, 576, 577},
                                         std::tuple{257, 1536, 576}));

// A slice that starts at an odd element is not aligned for 128-bit loads.
TEST_F(CudaBackendTest, LinearAcceptsUnalignedViews) {
  constexpr std::int64_t kIn = 16;
  CudaBackend backend;
  const Tensor storage = random_tensor({1 + 4 * kIn}, 3);
  const Tensor w = random_tensor({9, kIn}, 4);
  const Tensor device_x = backend.upload(storage).slice(1, 4 * kIn).reshape({4, kIn});
  const Tensor device_w = backend.upload(w);
  const Tensor device_out = backend.allocate(DType::kF32, {4, 9});
  const Tensor out = make_host_tensor(DType::kF32, {4, 9});
  for (std::string_view variant : backend.variants(Op::kLinear)) {
    SCOPED_TRACE(std::string(variant));
    backend.select_variant(Op::kLinear, variant);
    backend.linear(device_x, device_w, device_out);
    backend.copy_to_host(device_out, out);
    expect_linear(storage.host<float>().data() + 1, w.host<float>().data(),
                  out.host<float>().data(), 4, kIn, 9);
  }
}

// The same checks that the emulated kernels pass on the host.
TEST_F(CudaBackendTest, RowCopies) {
  CudaBackend backend;
  testing_support::check_row_copies(backend);
}
TEST_F(CudaBackendTest, Elementwise) {
  CudaBackend backend;
  testing_support::check_elementwise(backend);
}
TEST_F(CudaBackendTest, RmsNorm) {
  CudaBackend backend;
  testing_support::check_rms_norm(backend);
}
TEST_F(CudaBackendTest, Rope) {
  CudaBackend backend;
  testing_support::check_rope(backend);
}
TEST_F(CudaBackendTest, Attention) {
  CudaBackend backend;
  testing_support::check_attention(backend);
  testing_support::check_attention_after_nan(backend);
}
TEST_F(CudaBackendTest, TinyLlama) {
  CudaBackend backend;
  for (std::string_view variant : backend.variants(Op::kLinear)) {
    SCOPED_TRACE(std::string(variant));
    backend.select_variant(Op::kLinear, variant);
    testing_support::check_tiny_llama(backend);
  }
}

TEST_F(CudaBackendTest, PretrainedModel) {
  const char* directory = std::getenv("TENSORFORGE_MODEL_DIR");
  if (directory == nullptr) GTEST_SKIP() << "TENSORFORGE_MODEL_DIR is not set";
  CudaBackend backend;
  EXPECT_LT(testing_support::largest_pretrained_difference(backend, directory, 300, 8), 1e-3f);
}

}  // namespace
}  // namespace tensorforge::cuda
