// Compares each kernel with the output of PyTorch and Hugging Face Transformers for the same input.
// tools/make_fixtures.py writes the fixture.

#include <gtest/gtest.h>

#include <filesystem>
#include <numeric>
#include <string>
#include <vector>

#include "tensorforge/cpu/kernels.h"
#include "tensorforge/safetensors.h"

namespace tensorforge::cpu {
namespace {

class KernelReferenceTest : public testing::Test {
 protected:
  Tensor load(const char* name) const { return file_.load_f32(name); }

  void expect_matches(const std::vector<float>& actual, const char* name, float tolerance) const {
    const Tensor expected = load(name);
    ASSERT_EQ(actual.size(), expected.host<float>().size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
      ASSERT_NEAR(actual[i], expected.host<float>()[i], tolerance) << name << " element " << i;
    }
  }

  SafetensorsFile file_{std::filesystem::path(TENSORFORGE_FIXTURE_DIR) / "kernels.safetensors"};
};

TEST_F(KernelReferenceTest, RmsNorm) {
  const Tensor x = load("norm.x");
  std::vector<float> out(x.host<float>().size());
  rms_norm(x.host<float>().data(), load("norm.weight").host<float>().data(), out.data(), x.dim(0),
           x.dim(1), 1e-5f);
  expect_matches(out, "norm.out", 2e-6f);
}

TEST_F(KernelReferenceTest, Rope) {
  constexpr std::int32_t kPast = 7;
  const Tensor x = load("rope.x");
  const std::int64_t head_dim = x.dim(2);
  const std::int64_t table_rows = kPast + x.dim(0);
  std::vector<std::int32_t> positions(static_cast<std::size_t>(x.dim(0)));
  std::iota(positions.begin(), positions.end(), kPast);
  std::vector<float> cos(static_cast<std::size_t>(table_rows * head_dim / 2));
  std::vector<float> sin(cos.size());
  rope_table(cos.data(), sin.data(), table_rows, head_dim, 100000.0);
  std::vector<float> out(x.host<float>().begin(), x.host<float>().end());
  apply_rope(out.data(), cos.data(), sin.data(), positions, x.dim(1), head_dim);
  expect_matches(out, "rope.out", 2e-6f);
}

TEST_F(KernelReferenceTest, GroupedAttentionWithCachedPositions) {
  const Tensor q = load("attention.q");
  const Tensor k = load("attention.k");
  const Tensor v = load("attention.v");
  const AttentionShape shape{.heads = q.dim(1), .kv_heads = k.dim(1), .head_dim = q.dim(2)};
  const std::int32_t block = 0;  // The whole context in one block.
  const AttentionSequence sequence{q.dim(0), k.dim(0), {&block, 1}};
  ThreadPool pool(2);
  std::vector<float> out(q.host<float>().size());
  attention(q.host<float>().data(), k.host<float>().data(), v.host<float>().data(), out.data(),
            shape, {{&sequence, 1}, k.dim(0)}, pool);
  expect_matches(out, "attention.out", 2e-6f);
}

TEST_F(KernelReferenceTest, GatedSilu) {
  const Tensor gate = load("silu.gate");
  std::vector<float> out(gate.host<float>().size());
  gated_silu(gate.host<float>().data(), load("silu.up").host<float>().data(), out.data(),
             gate.size());
  expect_matches(out, "silu.out", 4e-6f);
}

TEST_F(KernelReferenceTest, Softmax) {
  const Tensor x = load("softmax.x");
  std::vector<float> out(x.host<float>().begin(), x.host<float>().end());
  softmax(out);
  expect_matches(out, "softmax.out", 1e-6f);
}

}  // namespace
}  // namespace tensorforge::cpu
