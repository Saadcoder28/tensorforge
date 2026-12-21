#include "tensorforge/sampler.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "tensorforge/error.h"

namespace tensorforge {
namespace {

std::vector<float> logits_for(const std::vector<float>& probabilities) {
  std::vector<float> logits;
  for (float probability : probabilities) logits.push_back(std::log(probability));
  return logits;
}

std::vector<int> count_samples(const SamplingParams& params, const std::vector<float>& logits,
                               int draws) {
  Sampler sampler(params);
  std::vector<int> counts(logits.size());
  for (int i = 0; i < draws; ++i) ++counts[static_cast<std::size_t>(sampler.sample(logits))];
  return counts;
}

TEST(SamplerTest, ZeroTemperatureIsGreedyWithLowestIdOnTies) {
  Sampler sampler({});
  EXPECT_EQ(sampler.sample(std::vector<float>{1, 5, 5, 2}), 1);
}

TEST(SamplerTest, FrequenciesFollowTheDistribution) {
  constexpr int kDraws = 40000;
  const std::vector<float> probabilities = {0.1f, 0.6f, 0.3f};
  const auto counts =
      count_samples({.temperature = 1.0f, .seed = 7}, logits_for(probabilities), kDraws);
  for (std::size_t i = 0; i < counts.size(); ++i) {
    // Five standard deviations of a binomial count.
    const double p = static_cast<double>(probabilities[i]);
    EXPECT_NEAR(counts[i], kDraws * p, 5 * std::sqrt(kDraws * p * (1 - p)));
  }
}

TEST(SamplerTest, TemperatureSharpensTheDistribution) {
  // At temperature 0.5 probabilities are squared and renormalized: 0.8^2 / (0.8^2 + 0.2^2).
  const auto counts =
      count_samples({.temperature = 0.5f, .seed = 3}, logits_for({0.2f, 0.8f}), 20000);
  EXPECT_NEAR(counts[1] / 20000.0, 0.64 / 0.68, 0.01);
}

TEST(SamplerTest, TopKKeepsOnlyTheLikeliest) {
  const auto counts = count_samples({.temperature = 1.0f, .top_k = 2, .seed = 1},
                                    logits_for({0.1f, 0.3f, 0.2f, 0.4f}), 2000);
  EXPECT_EQ(counts[0], 0);
  EXPECT_EQ(counts[2], 0);
  EXPECT_GT(counts[1], 0);
  EXPECT_GT(counts[3], 0);
}

TEST(SamplerTest, TopPKeepsTheSmallestSufficientSet) {
  const std::vector<float> logits = logits_for({0.15f, 0.5f, 0.05f, 0.3f});
  const auto counts = count_samples({.temperature = 1.0f, .top_p = 0.7f, .seed = 1}, logits, 2000);
  EXPECT_EQ(counts[0], 0);
  EXPECT_EQ(counts[2], 0);
  EXPECT_GT(counts[3], 0);
  // The likeliest token always survives, even when it alone exceeds top_p.
  EXPECT_EQ(count_samples({.temperature = 1.0f, .top_p = 0.01f}, logits, 100)[1], 100);
}

TEST(SamplerTest, SeedDeterminesTheSequence) {
  const std::vector<float> logits(100, 0.0f);
  const auto draw = [&](std::uint64_t seed) {
    Sampler sampler({.temperature = 1.0f, .seed = seed});
    std::vector<std::int32_t> tokens;
    for (int i = 0; i < 20; ++i) tokens.push_back(sampler.sample(logits));
    return tokens;
  };
  EXPECT_EQ(draw(5), draw(5));
  EXPECT_NE(draw(5), draw(6));
}

TEST(SamplerTest, HandlesExtremeLogits) {
  const float infinity = std::numeric_limits<float>::infinity();
  Sampler sampler({.temperature = 1e-30f});
  EXPECT_EQ(sampler.sample(std::vector<float>{1e30f, -infinity, 1e30f - 1e28f}), 0);
  Sampler warm({.temperature = 1.0f});
  EXPECT_THROW(warm.sample(std::vector<float>{0.0f, NAN}), Error);
  EXPECT_THROW(warm.sample(std::vector<float>{-infinity, -infinity}), Error);
  EXPECT_THROW(warm.sample({}), Error);
}

TEST(SamplerTest, RejectsBadParameters) {
  EXPECT_THROW(Sampler({.temperature = -1.0f}), Error);
  EXPECT_THROW(Sampler({.temperature = NAN}), Error);
  EXPECT_THROW(Sampler({.top_k = -1}), Error);
  EXPECT_THROW(Sampler({.top_p = 0.0f}), Error);
  EXPECT_THROW(Sampler({.top_p = 1.5f}), Error);
}

}  // namespace
}  // namespace tensorforge
