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
  EXPECT_THROW(backend.gather_rows(weight, tokens, filled(backend, {1, 4}, 0)), Error);
  EXPECT_THROW(backend.scatter_rows(filled(backend, {1, 4}, 0), tokens, weight), Error);

  const Tensor q = filled(backend, {2, 3, 4}, 0);
  const auto attend = [&](std::int64_t kv_heads, AttentionSequence sequence) {
    const Tensor kv = filled(backend, {8, kv_heads, 4}, 0);
    backend.attention(q, kv, kv, {{&sequence, 1}, 4}, filled(backend, {2, 3, 4}, 0));
  };
  const std::vector<std::int32_t> blocks = {1, 0};
  const std::vector<std::int32_t> missing = {2, 0};
  EXPECT_NO_THROW(attend(1, {2, 5, blocks}));
  EXPECT_THROW(attend(2, {2, 5, blocks}), Error);   // Heads do not divide.
  EXPECT_THROW(attend(1, {1, 5, blocks}), Error);   // Rows are not covered.
  EXPECT_THROW(attend(1, {2, 1, blocks}), Error);   // Context is shorter than the queries.
  EXPECT_THROW(attend(1, {2, 9, blocks}), Error);   // Needs a third block.
  EXPECT_THROW(attend(1, {2, 5, missing}), Error);  // No such block.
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
