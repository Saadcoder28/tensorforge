#include "tensorforge/sched/simulator.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "tensorforge/error.h"

namespace tensorforge::sched {
namespace {

// 10 ms per iteration plus 1 ms per row.
double line(std::size_t, const Load& load) {
  return 0.010 + 0.001 * static_cast<double>(load.rows);
}

LatencyTable line_table() { return {{"k"}, {1, 512, 1024}, {0, 1000}, line}; }

TEST(WorkloadTest, MatchesTheRequestedDistribution) {
  const auto workload = make_workload({.requests = 20000, .rate = 5.0, .seed = 1});
  EXPECT_NEAR(workload.back().arrival, 4000, 5 * std::sqrt(20000.0) / 5.0);
  std::vector<double> prompts;
  for (const auto& request : workload) {
    prompts.push_back(static_cast<double>(request.prompt_tokens));
  }
  EXPECT_NEAR(percentiles(prompts).p50, 512, 25);
  EXPECT_TRUE(std::is_sorted(workload.begin(), workload.end(),
                             [](const auto& a, const auto& b) { return a.arrival < b.arrival; }));
  const auto same = make_workload({.requests = 20000, .rate = 5.0, .seed = 1});
  EXPECT_EQ(same.back().arrival, workload.back().arrival);
}

TEST(PercentilesTest, UsesNearestRank) {
  std::vector<double> values(100);
  std::iota(values.begin(), values.end(), 1.0);
  const Percentiles result = percentiles(values);
  EXPECT_EQ(result.p50, 50);
  EXPECT_EQ(result.p95, 95);
  EXPECT_EQ(result.p99, 99);
  EXPECT_EQ(percentiles({7}).p50, 7);
  EXPECT_EQ(percentiles({}).p99, 0);
}

TEST(SimulatorTest, SingleRequestMatchesHandCalculation) {
  const std::vector<SimulatedRequest> workload = {{2.0, 90, 3}};
  const LatencyTable table = line_table();
  const SimulationResult result = simulate(workload, {}, line, table, table);
  // One prefill of 100 ms, then two decode steps of 11 ms.
  EXPECT_NEAR(result.first_token.p50, 0.100, 1e-9);
  EXPECT_NEAR(result.token_interval.p99, 0.011, 1e-9);
  EXPECT_NEAR(result.duration, 2.122, 1e-9);
  EXPECT_EQ(result.iterations, 3);
  EXPECT_EQ(result.met_targets, 1);
  EXPECT_NEAR(result.mean_prediction_error, 0, 1e-9);
}

TEST(SimulatorTest, DeadlinesProtectRunningDecodes) {
  // A long prompt arrives while the first request is decoding.
  const std::vector<SimulatedRequest> workload = {{0.0, 10, 100}, {0.1, 1000, 1}};
  const LatencyTable table = line_table();
  SimulationOptions options{.first_token_target = 100, .token_target = 0.05};
  EXPECT_EQ(simulate(workload, options, line, table, table).met_targets, 2);
  options.policy = {.chunk = ChunkRule::kFixedBudget, .token_budget = 2000};
  // One 1.01 s iteration stalls the decode, though its mean still recovers in this case.
  EXPECT_GT(simulate(workload, options, line, table, table).token_interval.p99, 1.0);
}

TEST(SimulatorTest, EveryRequestFinishesUnderPressure) {
  const auto workload = make_workload(
      {.requests = 200, .rate = 50, .prompt_median = 200, .output_median = 30, .max_tokens = 400});
  const LatencyTable table = line_table();
  const std::int64_t expected_tokens =
      std::accumulate(workload.begin(), workload.end(), std::int64_t{0},
                      [](std::int64_t sum, const auto& r) { return sum + r.output_tokens; });
  for (ChunkRule rule : {ChunkRule::kFixedBudget, ChunkRule::kDeadline}) {
    const SimulationOptions options{.policy = {.chunk = rule, .max_rows = 512},
                                    .max_running = 8,
                                    .cache_tokens = 1500,
                                    .noise = 0.2};
    const SimulationResult result = simulate(workload, options, line, table, table);
    EXPECT_EQ(result.completed, 200);
    EXPECT_NEAR(result.output_tokens_per_second * result.duration,
                static_cast<double>(expected_tokens), 1e-3);
    EXPECT_GT(result.mean_prediction_error, 0.05);
  }
}

TEST(SimulatorTest, SameSeedsGiveTheSameResult) {
  const auto workload = make_workload({.requests = 100, .rate = 5});
  const LatencyTable table = line_table();
  const SimulationOptions options{.noise = 0.1, .noise_seed = 9};
  EXPECT_EQ(simulate(workload, options, line, table, table).duration,
            simulate(workload, options, line, table, table).duration);
}

TEST(SimulatorTest, RejectsImpossibleWorkloads) {
  const LatencyTable table = line_table();
  const std::vector<SimulatedRequest> large = {{0, 200'000, 1}};
  EXPECT_THROW(simulate(large, {}, line, table, table), Error);
  const std::vector<SimulatedRequest> unsorted = {{1, 1, 1}, {0, 1, 1}};
  EXPECT_THROW(simulate(unsorted, {}, line, table, table), Error);
}

}  // namespace
}  // namespace tensorforge::sched
