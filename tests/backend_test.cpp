#include "tensorforge/backend.h"

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "tensorforge/cpu/cpu_backend.h"

namespace tensorforge {
namespace {

Tensor filled(Backend& backend, Shape shape, float value) {
  Tensor tensor = backend.allocate(DType::kF32, std::move(shape));
  for (float& element : tensor.host<float>()) element = value;
  return tensor;
}

TEST(BackendTest, RejectsMismatchedShapes) {
  cpu::CpuBackend backend(1);
  const Tensor x = filled(backend, {2, 4}, 1);
  const Tensor weight = filled(backend, {3, 4}, 1);
  EXPECT_NO_THROW(backend.linear(x, weight, filled(backend, {2, 3}, 0)));
  EXPECT_THROW(backend.linear(x, weight, filled(backend, {3, 2}, 0)), Error);
  EXPECT_THROW(backend.linear(x, filled(backend, {4, 3}, 1), filled(backend, {2, 4}, 0)), Error);
  EXPECT_THROW(backend.add(x, weight), Error);
  const std::vector<std::int32_t> tokens = {3};
  EXPECT_THROW(backend.embed(weight, tokens, filled(backend, {1, 4}, 0)), Error);
  const Tensor q = filled(backend, {2, 3, 4}, 0);
  EXPECT_THROW(
      backend.attention(q, filled(backend, {2, 2, 4}, 0), filled(backend, {2, 2, 4}, 0), q), Error);
}

TEST(BackendTest, SelectsKernelVariantsAndReportsCalls) {
  cpu::CpuBackend backend(1);
  std::vector<KernelEvent> events;
  backend.set_observer([&](const KernelEvent& event) { events.push_back(event); });
  const Tensor x = filled(backend, {2, 4}, 1);
  const Tensor weight = filled(backend, {3, 4}, 2);
  const Tensor out = filled(backend, {2, 3}, 0);
  backend.linear(x, weight, out);
  backend.select_variant(Op::kLinear, "reference");
  backend.linear(x, weight, out);
  backend.set_observer(nullptr);
  backend.linear(x, weight, out);

  ASSERT_EQ(events.size(), 2u);
  EXPECT_EQ(events[0].variant, "tiled");
  EXPECT_EQ(events[1].variant, "reference");
  EXPECT_EQ(events[1].op, Op::kLinear);
  EXPECT_EQ(events[1].rows, 2);
  EXPECT_EQ(events[1].width, 3);
  EXPECT_GE(events[1].duration.count(), 0);
  EXPECT_THROW(backend.select_variant(Op::kLinear, "missing"), Error);
}

TEST(BackendTest, UploadCopies) {
  cpu::CpuBackend backend(1);
  const Tensor host = filled(backend, {3}, 4);
  const Tensor device = backend.upload(host);
  host.host<float>()[0] = 0;
  EXPECT_EQ(device.host<float>()[0], 4.0f);
}

}  // namespace
}  // namespace tensorforge
