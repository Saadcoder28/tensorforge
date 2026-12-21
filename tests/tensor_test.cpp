#include "tensorforge/tensor.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>

namespace tensorforge {
namespace {

Tensor iota(Shape shape) {
  Tensor tensor = make_host_tensor(DType::kF32, std::move(shape));
  auto values = tensor.host<float>();
  std::iota(values.begin(), values.end(), 0.0f);
  return tensor;
}

TEST(TensorTest, ReportsShapeAndSize) {
  const Tensor tensor = make_host_tensor(DType::kBF16, {2, 3, 4});
  EXPECT_EQ(tensor.size(), 24);
  EXPECT_EQ(tensor.bytes(), 48u);
  EXPECT_EQ(tensor.dim(1), 3);
  EXPECT_THROW(tensor.dim(3), Error);
}

TEST(TensorTest, HostMemoryIsCacheLineAligned) {
  const Tensor tensor = make_host_tensor(DType::kF32, {3});
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(tensor.raw()) % 64, 0u);
}

TEST(TensorTest, SliceSharesStorage) {
  const Tensor tensor = iota({4, 3});
  const Tensor rows = tensor.slice(1, 2);
  EXPECT_EQ(rows.shape(), (Shape{2, 3}));
  EXPECT_EQ(rows.host<float>()[0], 3.0f);
  rows.host<float>()[0] = -1.0f;
  EXPECT_EQ(tensor.host<float>()[3], -1.0f);
}

TEST(TensorTest, SlicesCompose) {
  const Tensor tensor = iota({8, 2});
  EXPECT_EQ(tensor.slice(2, 5).slice(3, 1).host<float>()[1], 11.0f);
}

TEST(TensorTest, RejectsOutOfRangeViews) {
  const Tensor tensor = iota({4, 3});
  EXPECT_NO_THROW(tensor.slice(4, 0));
  EXPECT_THROW(tensor.slice(3, 2), Error);
  EXPECT_THROW(tensor.slice(-1, 1), Error);
  EXPECT_THROW(tensor.slice(1, std::numeric_limits<std::int64_t>::max()), Error);
  EXPECT_THROW(tensor.reshape({5, 3}), Error);
}

TEST(TensorTest, RejectsWrongElementTypeAndDevice) {
  EXPECT_THROW(iota({2}).host<std::int32_t>(), Error);
  float storage[2] = {};
  auto buffer = std::make_shared<Buffer>(storage, sizeof(storage), DeviceType::kCuda, nullptr);
  EXPECT_THROW(Tensor(buffer, 0, DType::kF32, {2}).host<float>(), Error);
}

TEST(TensorTest, RejectsOverflowingShapes) {
  EXPECT_THROW(element_count({std::int64_t{1} << 40, std::int64_t{1} << 40}), Error);
  EXPECT_THROW(element_count({-1}), Error);
  EXPECT_EQ(element_count({0, 5}), 0);
  EXPECT_EQ(element_count({}), 1);
}

TEST(TensorTest, StorageOutlivesTheOriginalHandle) {
  Tensor view;
  {
    const Tensor tensor = iota({4});
    view = tensor.slice(2, 1);
  }
  EXPECT_EQ(view.host<float>()[0], 2.0f);
}

}  // namespace
}  // namespace tensorforge
