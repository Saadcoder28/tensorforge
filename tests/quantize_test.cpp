#include "tensorforge/quantize.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "backend_check.h"
#include "tensorforge/cpu/kernels.h"
#include "tensorforge/evaluate.h"

namespace tensorforge {
namespace {

using testing_support::random_tensor;

const std::filesystem::path kModel = std::filesystem::path(TENSORFORGE_FIXTURE_DIR) / "tiny_llama";

Tensor matrix(Shape shape, const std::vector<float>& values) {
  const Tensor tensor = make_host_tensor(DType::kF32, std::move(shape));
  std::ranges::copy(values, tensor.host<float>().begin());
  return tensor;
}

std::vector<float> values_of(const Tensor& tensor) {
  const auto values = tensor.host<const float>();
  return {values.begin(), values.end()};
}

class QuantizeTest : public testing::TestWithParam<QuantBits> {
 protected:
  ThreadPool pool_{3};
  ThreadPool single_{1};
};

// Weights that are exact multiples of a power of two survive unchanged, so every code must end up
// at its place. 40 columns leave a second group with padding.
TEST_P(QuantizeTest, KeepsRepresentableWeights) {
  std::vector<float> weights(3 * 40);
  for (std::size_t i = 0; i < weights.size(); ++i) {
    weights[i] = 0.25f * (static_cast<float>(i * 7 % 16) - 8.0f);
  }
  for (std::size_t row = 0; row < 3; ++row) weights[row * 40 + 33] = weights[row * 40 + 1] = -2.0f;
  if (GetParam() == QuantBits::k8) {
    for (float& weight : weights) weight = weight == -2.0f ? -127.0f : weight * 4.0f;
  }
  const QuantizedMatrix quantized = quantize(matrix({3, 40}, weights), GetParam(), pool_);
  EXPECT_EQ(quantized.groups(), 2);
  EXPECT_EQ(values_of(dequantize(quantized)), weights);
}

TEST_P(QuantizeTest, ErrorIsBoundedByTheScale) {
  const Tensor weights = random_tensor({50, 100}, 1);
  const QuantizedMatrix quantized = quantize(weights, GetParam(), pool_);
  const std::vector<float> plain = values_of(dequantize(quantized));
  const auto original = weights.host<const float>();
  double error = 0;
  double power = 0;
  for (std::size_t i = 0; i < plain.size(); ++i) {
    error += std::pow(plain[i] - original[i], 2);
    power += std::pow(original[i], 2);
  }
  // A uniform error of one step has a variance of step^2 / 12. The step is about the largest weight
  // of a group divided by 127 or 8, and the largest of 32 normal weights is about 2.2 deviations.
  EXPECT_LT(std::sqrt(error / power), GetParam() == QuantBits::k8 ? 0.006 : 0.09);
  EXPECT_EQ(quantized.bytes(), GetParam() == QuantBits::k8 ? 50u * 4 * 34 : 50u * 4 * 18);
}

TEST_P(QuantizeTest, HandlesZerosAndRejectsNonFiniteWeights) {
  const std::vector<float> zeros(64);
  EXPECT_EQ(values_of(dequantize(quantize(matrix({2, 32}, zeros), GetParam(), pool_))), zeros);
  for (float bad :
       {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    std::vector<float> weights(64, 1.0f);
    weights[40] = bad;
    EXPECT_THROW(quantize(matrix({2, 32}, weights), GetParam(), pool_), Error);
  }
}

TEST_P(QuantizeTest, LinearEqualsDequantizedWeightsExactly) {
  for (int in_dim : {1, 15, 16, 31, 32, 33, 576}) {
    const int out_dim = 131;
    const QuantizedMatrix w = quantize(random_tensor({out_dim, in_dim}, 2), GetParam(), pool_);
    const std::vector<float> plain = values_of(dequantize(w));
    for (int rows : {1, 3, 6}) {
      const std::vector<float> x = testing_support::random_values(rows * in_dim, 3);
      std::vector<float> expected(static_cast<std::size_t>(rows * out_dim));
      cpu::linear_tiled(x.data(), plain.data(), expected.data(), rows, in_dim, out_dim, pool_);
      for (ThreadPool* pool : {&pool_, &single_}) {
        std::vector<float> actual(expected.size(), std::numeric_limits<float>::quiet_NaN());
        cpu::linear_quantized(x.data(), w, actual.data(), rows, *pool);
        EXPECT_EQ(actual, expected) << in_dim << " " << rows << " " << pool->size();
      }
    }
  }
}

TEST_P(QuantizeTest, GathersRows) {
  cpu::CpuBackend backend(1);
  const QuantizedMatrix table = quantize(random_tensor({5, 40}, 4), GetParam(), pool_);
  const std::vector<float> plain = values_of(dequantize(table));
  const Tensor out = make_host_tensor(DType::kF32, {2, 40});
  const std::vector<std::int32_t> rows = {4, 1};
  backend.gather_rows(table, rows, out);
  std::vector<float> expected(plain.begin() + 160, plain.end());
  expected.insert(expected.end(), plain.begin() + 40, plain.begin() + 80);
  EXPECT_EQ(values_of(out), expected);
  const std::vector<std::int32_t> outside = {5, 0};
  EXPECT_THROW(backend.gather_rows(table, outside, out), Error);
  EXPECT_THROW(backend.linear(random_tensor({1, 39}, 1), table, random_tensor({1, 5}, 1)), Error);
}

INSTANTIATE_TEST_SUITE_P(Bits, QuantizeTest, testing::Values(QuantBits::k8, QuantBits::k4),
                         [](const auto& bits) {
                           return bits.param == QuantBits::k8 ? "Int8" : "Int4";
                         });

std::vector<std::int32_t> some_tokens(int count) {
  std::vector<std::int32_t> tokens;
  for (int i = 0; i < count; ++i) tokens.push_back(i * 37 % 512);
  return tokens;
}

TEST(QuantizedModelTest, LogitsStayCloseAndDoNotDependOnTheChunks) {
  cpu::CpuBackend backend(2);
  const auto tokens = some_tokens(20);
  const auto run = [&](const LlamaModel& model, std::size_t chunk) {
    KvBlockPool pool(backend, model.config(), 5, 4);
    SequenceCache cache(pool);
    std::vector<float> logits;
    for (std::size_t start = 0; start < tokens.size(); start += chunk) {
      const auto part = std::span(tokens).subspan(start, chunk);
      const auto values = values_of(model.forward(part, cache, Logits::kEveryPosition));
      logits.insert(logits.end(), values.begin(), values.end());
    }
    return logits;
  };
  const LlamaModel plain = LlamaModel::load(kModel, backend);
  const std::vector<float> expected = run(plain, 20);
  double power = 0;
  for (float value : expected) power += value * value;
  std::int64_t bytes = plain.weight_bytes();
  // Random weights amplify errors far more than trained ones, so the limits are loose. The exact
  // tests above are the strict ones.
  double smallest_error = 0;
  for (const auto& [name, limit] : {std::pair{"int8", 0.1}, std::pair{"int4", 0.8}}) {
    const LlamaModel model = LlamaModel::load(kModel, backend, parse_weight_format(name));
    const std::vector<float> logits = run(model, 20);
    double error = 0;
    for (std::size_t i = 0; i < logits.size(); ++i) error += std::pow(logits[i] - expected[i], 2);
    const double relative = std::sqrt(error / power);
    EXPECT_LT(relative, limit) << name;
    EXPECT_GT(relative, smallest_error) << name;  // Fewer bits must cost something.
    smallest_error = relative;
    EXPECT_LT(model.weight_bytes(), bytes) << name;
    bytes = model.weight_bytes();
    // One row at a time takes the other path through the kernel.
    const std::vector<float> single = run(model, 1);
    for (std::size_t i = 0; i < logits.size(); ++i) ASSERT_NEAR(single[i], logits[i], 5e-5f);
  }
  EXPECT_THROW(parse_weight_format("int2"), Error);
}

TEST(TextLossTest, AveragesTheLogProbabilityOfTheNextToken) {
  cpu::CpuBackend backend(2);
  const LlamaModel model = LlamaModel::load(kModel, backend);
  const auto tokens = some_tokens(25);  // Two windows of 10. The rest is left out.
  double expected = 0;
  for (std::size_t start : {0u, 10u}) {
    for (std::size_t length = 1; length < 10; ++length) {
      KvBlockPool pool(backend, model.config(), 1, 32);
      SequenceCache cache(pool);
      const auto logits = values_of(model.forward(std::span(tokens).subspan(start, length), cache));
      double total = 0;
      for (float value : logits) total += std::exp(static_cast<double>(value));
      expected -= logits[static_cast<std::size_t>(tokens[start + length])] - std::log(total);
    }
  }
  const TextLoss loss = text_loss(model, tokens, 10);
  EXPECT_EQ(loss.tokens, 18);
  EXPECT_NEAR(loss.mean_nll, expected / 18, 1e-4);
  EXPECT_NEAR(loss.perplexity(), std::exp(expected / 18), 0.1);
  EXPECT_THROW(text_loss(model, tokens, 26), Error);
  EXPECT_THROW(text_loss(model, tokens, 1), Error);
}

}  // namespace
}  // namespace tensorforge
