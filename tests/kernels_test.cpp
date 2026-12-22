#include "tensorforge/cpu/kernels.h"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <tuple>
#include <vector>

#include "linear_check.h"
#include "tensorforge/error.h"
#include "tensorforge/safetensors.h"

namespace tensorforge::cpu {
namespace {

using testing_support::expect_linear;
using testing_support::random_values;

TEST(MatmulTest, MatchesHandComputedProduct) {
  const std::vector<float> a = {1, 2, 3, 4, 5, 6};     // 2 x 3
  const std::vector<float> b = {7, 8, 9, 10, 11, 12};  // 3 x 2
  std::vector<float> c(4);
  matmul_reference(a.data(), b.data(), c.data(), 2, 3, 2);
  EXPECT_EQ(c, (std::vector<float>{58, 64, 139, 154}));
}

class LinearTest : public testing::TestWithParam<std::tuple<int, int, int>> {};

// Sizes sit on both sides of the SIMD width, the unroll factor and the tile size.
TEST_P(LinearTest, TiledMatchesReference) {
  const auto [rows, in_dim, out_dim] = GetParam();
  const auto x = random_values(rows * in_dim, 1);
  const auto w = random_values(out_dim * in_dim, 2);
  std::vector<float> w_transposed(w.size());
  for (int j = 0; j < out_dim; ++j) {
    for (int i = 0; i < in_dim; ++i) {
      w_transposed[static_cast<std::size_t>(i * out_dim + j)] =
          w[static_cast<std::size_t>(j * in_dim + i)];
    }
  }
  std::vector<float> expected(static_cast<std::size_t>(rows * out_dim));
  std::vector<float> reference(expected.size());
  std::vector<float> tiled(expected.size());
  ThreadPool pool(3);
  matmul_reference(x.data(), w_transposed.data(), expected.data(), rows, in_dim, out_dim);
  linear_reference(x.data(), w.data(), reference.data(), rows, in_dim, out_dim);
  linear_tiled(x.data(), w.data(), tiled.data(), rows, in_dim, out_dim, pool);
  EXPECT_EQ(reference, expected);
  expect_linear(x.data(), w.data(), tiled.data(), rows, in_dim, out_dim);
}

// Widening is exact, so the results are too. Every tail length of the vector loop is covered.
TEST(Bf16LinearTest, EqualsWidenedWeightsExactly) {
  ThreadPool pool(3);
  ThreadPool single(1);  // Gets all tiles in one piece.
  for (int in_dim : {1, 7, 15, 16, 17, 40, 576}) {
    const int out_dim = 131;
    for (int rows : {1, 3, 6}) {  // A tile is widened first if it has enough input rows.
      const auto x = random_values(rows * in_dim, 1);
      auto wide = random_values(out_dim * in_dim, 2);
      std::vector<std::uint16_t> narrow(wide.size());
      for (std::size_t i = 0; i < wide.size(); ++i) {
        narrow[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(wide[i]) >> 16);
        wide[i] = bfloat_to_float(narrow[i]);
      }
      std::vector<float> expected(static_cast<std::size_t>(rows * out_dim));
      std::vector<float> actual(expected.size());
      linear_tiled(x.data(), wide.data(), expected.data(), rows, in_dim, out_dim, pool);
      linear_tiled(x.data(), narrow.data(), actual.data(), rows, in_dim, out_dim, pool);
      EXPECT_EQ(actual, expected) << in_dim << " " << rows;
      linear_tiled(x.data(), narrow.data(), actual.data(), rows, in_dim, out_dim, single);
      EXPECT_EQ(actual, expected) << in_dim << " " << rows << " on one thread";
      linear_reference(x.data(), wide.data(), expected.data(), rows, in_dim, out_dim);
      linear_reference(x.data(), narrow.data(), actual.data(), rows, in_dim, out_dim);
      EXPECT_EQ(actual, expected) << in_dim << " " << rows;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Sizes, LinearTest,
                         testing::Values(std::tuple{1, 1, 1}, std::tuple{2, 15, 3},
                                         std::tuple{3, 16, 4}, std::tuple{5, 17, 9},
                                         std::tuple{2, 33, 7}, std::tuple{4, 576, 131},
                                         std::tuple{1, 3000, 50}));

TEST(SoftmaxTest, SurvivesLogitsThatOverflowExp) {
  std::vector<float> values = {1000.0f, 1001.0f, 999.0f};
  softmax(values);
  EXPECT_NEAR(values[1], 0.66524096f, 1e-6f);
  EXPECT_NEAR(values[0] + values[1] + values[2], 1.0f, 1e-6f);
}

TEST(SoftmaxTest, IsUnchangedByAConstantShift) {
  std::vector<float> a = {-1.5f, 0.25f, 2.0f};
  std::vector<float> b = {-65.5f, -63.75f, -62.0f};
  softmax(a);
  softmax(b);
  EXPECT_EQ(a, b);
}

TEST(SoftmaxTest, GivesMaskedEntriesZeroProbability) {
  std::vector<float> values = {0.0f, -std::numeric_limits<float>::infinity(), 0.0f};
  softmax(values);
  EXPECT_EQ(values, (std::vector<float>{0.5f, 0.0f, 0.5f}));
}

TEST(SoftmaxTest, RejectsInputWithoutADistribution) {
  const float infinity = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<std::vector<float>> bad = {
      {}, {-infinity, -infinity}, {infinity, 0.0f}, {nan, 1.0f}, {1.0f, nan}};
  for (auto& values : bad) EXPECT_THROW(softmax(values), Error);
}

TEST(RmsNormTest, NormalizesEachRowOnItsOwn) {
  const std::vector<float> x = {3, 4, 300, 400};
  const std::vector<float> weight = {1, 2};
  std::vector<float> out(4);
  rms_norm(x.data(), weight.data(), out.data(), 2, 2, 0.0f);
  const float rms = std::sqrt(12.5f);
  EXPECT_NEAR(out[0], 3 / rms, 1e-6f);
  EXPECT_NEAR(out[1], 8 / rms, 1e-6f);
  EXPECT_NEAR(out[2], out[0], 1e-6f);
  EXPECT_NEAR(out[3], out[1], 1e-6f);
}

TEST(RmsNormTest, EpsilonKeepsZeroRowsFinite) {
  std::vector<float> x(8, 0.0f);
  const std::vector<float> weight(8, 1.0f);
  rms_norm(x.data(), weight.data(), x.data(), 1, 8, 1e-5f);
  EXPECT_EQ(x, std::vector<float>(8, 0.0f));
}

// The property RoPE exists for: rotated dot products depend on relative position only.
TEST(RopeTest, DotProductDependsOnRelativePosition) {
  constexpr std::int64_t kDim = 16;
  constexpr std::int64_t kPositions = 64;
  std::vector<float> cos(kPositions * kDim / 2);
  std::vector<float> sin(cos.size());
  rope_table(cos.data(), sin.data(), kPositions, kDim, 10000.0);
  const auto q = random_values(kDim, 3);
  const auto k = random_values(kDim, 4);
  const auto rotated_dot = [&](std::int32_t q_position, std::int32_t k_position) {
    auto rotated_q = q;
    auto rotated_k = k;
    apply_rope(rotated_q.data(), cos.data(), sin.data(), {&q_position, 1}, 1, kDim);
    apply_rope(rotated_k.data(), cos.data(), sin.data(), {&k_position, 1}, 1, kDim);
    return dot(rotated_q.data(), rotated_k.data(), kDim);
  };
  EXPECT_NEAR(rotated_dot(9, 4), rotated_dot(55, 50), 1e-4f);
  EXPECT_GT(std::abs(rotated_dot(9, 4) - rotated_dot(9, 8)), 1e-2f);
}

TEST(RopeTest, PositionZeroIsTheIdentity) {
  std::vector<float> cos(4);
  std::vector<float> sin(4);
  rope_table(cos.data(), sin.data(), 1, 8, 10000.0);
  auto x = random_values(8, 5);
  const auto original = x;
  const std::int32_t position = 0;
  apply_rope(x.data(), cos.data(), sin.data(), {&position, 1}, 1, 8);
  EXPECT_EQ(x, original);
}

TEST(AttentionTest, IgnoresFuturePositions) {
  const AttentionShape shape{.heads = 4, .kv_heads = 2, .head_dim = 8};
  const std::int32_t block = 0;
  const AttentionSequence sequence{4, 4, {&block, 1}};
  const AttentionBatch batch{{&sequence, 1}, 4};
  const auto q = random_values(4 * 4 * 8, 6);
  auto k = random_values(4 * 2 * 8, 7);
  auto v = random_values(4 * 2 * 8, 8);
  ThreadPool pool(2);
  std::vector<float> before(q.size());
  std::vector<float> after(q.size());
  attention(q.data(), k.data(), v.data(), before.data(), shape, batch, pool);
  for (std::size_t i = 3 * 2 * 8; i < k.size(); ++i) k[i] = v[i] = 100.0f;
  attention(q.data(), k.data(), v.data(), after.data(), shape, batch, pool);
  const std::size_t last_row = 3 * 4 * 8;
  EXPECT_TRUE(std::equal(before.begin(), before.begin() + last_row, after.begin()));
  EXPECT_FALSE(std::equal(before.begin() + last_row, before.end(), after.begin() + last_row));
}

TEST(AttentionTest, UniformScoresAverageTheValues) {
  const AttentionShape shape{.heads = 1, .kv_heads = 1, .head_dim = 2};
  // Positions 0 to 3 are in block 1 and then block 0.
  const std::vector<std::int32_t> blocks = {1, 0};
  const AttentionSequence sequence{1, 4, blocks};
  const AttentionBatch batch{{&sequence, 1}, 2};
  const std::vector<float> q = {0, 0};
  const std::vector<float> k(8, 1.0f);
  const std::vector<float> v = {1, 10, 2, 20, 3, 30, 4, 40};
  std::vector<float> out(2);
  ThreadPool pool(1);
  attention(q.data(), k.data(), v.data(), out.data(), shape, batch, pool);
  EXPECT_EQ(out, (std::vector<float>{2.5f, 25.0f}));
}

TEST(GatedSiluTest, HandlesExtremeGates) {
  const std::vector<float> gate = {0.0f, 1.0f, 200.0f, -200.0f};
  const std::vector<float> up = {5.0f, 2.0f, 1.0f, 1.0f};
  std::vector<float> out(4);
  gated_silu(gate.data(), up.data(), out.data(), 4);
  EXPECT_EQ(out[0], 0.0f);
  EXPECT_NEAR(out[1], 2.0f * 0.7310586f, 1e-6f);
  EXPECT_EQ(out[2], 200.0f);
  EXPECT_EQ(out[3], 0.0f);
}

}  // namespace
}  // namespace tensorforge::cpu
