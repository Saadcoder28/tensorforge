#include "tensorforge/sched/planner.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <vector>

#include "tensorforge/error.h"

namespace tensorforge::sched {
namespace {

std::vector<std::int64_t> multiples(std::int64_t step, std::int64_t last) {
  std::vector<std::int64_t> values = {1};
  for (std::int64_t value = step; value <= last; value += step) values.push_back(value);
  return values;
}

// "small" costs 2 ms per row. "tiled" costs 1 ms per row, but always runs whole tiles of 64 and
// needs 20 ms of setup. Context is free, which keeps expected values easy to work out.
double stepped(std::size_t kernel, const Load& load) {
  const auto tiles = static_cast<double>((load.rows + 63) / 64);
  return kernel == 0 ? 0.002 * static_cast<double>(load.rows) : 0.020 + 0.064 * tiles;
}

LatencyTable stepped_table() {
  return {{"small", "tiled"}, multiples(16, 1024), {0, 100000}, stepped};
}

QueueState state_with(std::int64_t prompt, std::vector<double> slacks) {
  QueueState state;
  if (prompt > 0) state.prefill.push_back({100, prompt, 0});
  for (std::size_t i = 0; i < slacks.size(); ++i) {
    state.decode.push_back({static_cast<RequestId>(i), 10, slacks[i]});
  }
  return state;
}

TEST(LatencyTableTest, InterpolatesAndExtrapolates) {
  const LatencyTable table({"k"}, {1, 11, 21}, {0, 100}, [](std::size_t, const Load& load) {
    return 1.0 + static_cast<double>(load.rows) + 0.01 * static_cast<double>(load.context);
  });
  EXPECT_NEAR(table.seconds(0, {6, 50}), 7.5, 1e-12);
  EXPECT_NEAR(table.seconds(0, {31, 200}), 34.0, 1e-12);
  EXPECT_NEAR(table.seconds(0, {21, 100}), 23.0, 1e-12);
  EXPECT_THROW(table.seconds(1, {1, 0}), Error);
}

TEST(LatencyTableTest, RunningMaximumNeverFalls) {
  const LatencyTable table({"k"}, {1, 2, 3}, {0, 1}, [](std::size_t, const Load& load) {
    return load.rows == 2 ? 5.0 : 3.0;
  });
  const LatencyTable monotone = table.running_maximum();
  EXPECT_EQ(monotone.seconds(0, {1, 0}), 3.0);
  EXPECT_EQ(monotone.seconds(0, {3, 0}), 5.0);
}

TEST(LinearModelTest, RecoversALine) {
  const std::vector<std::int64_t> context = {0, 500, 9000};
  const LatencyTable table({"k"}, {1, 64, 700}, context, [](std::size_t, const Load& load) {
    return 0.01 + 2e-4 * static_cast<double>(load.rows) + 3e-7 * static_cast<double>(load.context);
  });
  const LinearModel model(table, context);
  EXPECT_NEAR(model.seconds(0, {333, 1234}), 0.01 + 2e-4 * 333 + 3e-7 * 1234, 1e-9);
}

TEST(PlannerTest, IdleStateGivesAnEmptyPlan) {
  const LatencyTable table = stepped_table();
  EXPECT_TRUE(plan_iteration({}, {}, table, table).empty());
}

TEST(PlannerTest, FixedBudgetCountsDecodesFirst) {
  const LatencyTable table = stepped_table();
  const Policy policy{
      .chunk = ChunkRule::kFixedBudget, .kernel = KernelRule::kFastest, .token_budget = 100};
  const Plan plan = plan_iteration(state_with(500, {1, 1, 1}), policy, table, table);
  ASSERT_EQ(plan.prefill.size(), 1u);
  EXPECT_EQ(plan.prefill[0].tokens, 97);
  EXPECT_EQ(plan.load.rows, 100);
}

TEST(PlannerTest, AlignmentRoundsTheWholeBatch) {
  const LatencyTable table = stepped_table();
  const Policy policy{.chunk = ChunkRule::kFixedBudget,
                      .kernel = KernelRule::kFastest,
                      .token_budget = 100,
                      .alignment = 64};
  EXPECT_EQ(plan_iteration(state_with(500, {1, 1}), policy, table, table).load.rows, 64);
  // A short prompt is finished rather than held back.
  EXPECT_EQ(plan_iteration(state_with(70, {1, 1}), policy, table, table).load.rows, 72);
}

TEST(PlannerTest, DeadlineLimitsTheChunk) {
  const LatencyTable table = stepped_table();
  // Four tiles take 0.276 s and five take 0.340 s.
  const Plan plan = plan_iteration(state_with(2000, {0.9, 0.3}), {}, table, table);
  EXPECT_EQ(plan.load.rows, 256);
  EXPECT_EQ(plan.kernel, 1u);
  EXPECT_LE(plan.predicted_seconds, 0.3);
}

TEST(PlannerTest, JointSearchBeatsSizingForOneKernel) {
  const LatencyTable table = stepped_table();
  const Policy chunk_only{.kernel = KernelRule::kFirst};
  const QueueState state = state_with(2000, {0.3});
  EXPECT_EQ(plan_iteration(state, chunk_only, table, table).load.rows, 144);
  EXPECT_EQ(plan_iteration(state, {}, table, table).load.rows, 256);
}

TEST(PlannerTest, PadsWhenALargerShapeIsFaster) {
  // Three rows take 9 s, but a padded batch of four takes 1 s.
  const LatencyTable table({"k"}, {1, 2, 3, 4, 8}, {0, 1000}, [](std::size_t, const Load& load) {
    return load.rows % 4 == 0 ? 1.0 : 9.0;
  });
  const QueueState state = state_with(0, {2, 2, 2});
  const Plan padded = plan_iteration(state, {}, table, table);
  EXPECT_EQ(padded.load.rows, 3);
  EXPECT_EQ(padded.padded_rows, 4);
  EXPECT_EQ(padded.predicted_seconds, 1.0);
  const Plan exact = plan_iteration(state, {.padding = false}, table, table);
  EXPECT_EQ(exact.padded_rows, 3);
  EXPECT_EQ(exact.predicted_seconds, 9.0);
}

TEST(PlannerTest, LateDecodesHoldPrefillBackUntilItStarves) {
  const LatencyTable table = stepped_table();
  QueueState state = state_with(500, {-0.1});
  EXPECT_TRUE(plan_iteration(state, {}, table, table).prefill.empty());
  state.iterations_without_prefill = 16;
  const Plan plan = plan_iteration(state, {}, table, table);
  ASSERT_EQ(plan.prefill.size(), 1u);
  EXPECT_EQ(plan.load.rows, 16);
}

TEST(PlannerTest, RejectsInvalidInput) {
  const LatencyTable table = stepped_table();
  EXPECT_THROW(plan_iteration({}, {.max_rows = 0}, table, table), Error);
  QueueState state;
  state.prefill.push_back({1, 0, 0});
  EXPECT_THROW(plan_iteration(state, {}, table, table), Error);
}

// Properties that must hold for every policy and any queue.
TEST(PlannerTest, RandomStatesGiveValidPlans) {
  const LatencyTable table = stepped_table();
  const std::vector<std::int64_t> context = {0, 100000};
  const LinearModel linear(table, context);
  std::mt19937 engine(4);
  const auto draw = [&](int low, int high) {
    return std::uniform_int_distribution<int>(low, high)(engine);
  };
  for (int round = 0; round < 3000; ++round) {
    QueueState state;
    for (int i = draw(0, 4); i > 0; --i) state.prefill.push_back({i, draw(1, 900), draw(0, 900)});
    for (int i = draw(0, 60); i > 0; --i) {
      state.decode.push_back({100 + i, draw(1, 2000), draw(-50, 600) * 1e-3});
    }
    state.iterations_without_prefill = draw(0, 20);
    const Policy policy{.chunk = static_cast<ChunkRule>(draw(0, 1)),
                        .kernel = static_cast<KernelRule>(draw(0, 2)),
                        .padding = draw(0, 1) == 1,
                        .token_budget = draw(1, 600),
                        .max_rows = draw(1, 1024),
                        .alignment = draw(0, 1) == 1 ? 64 : 1};
    const Plan plan = plan_iteration(state, policy, linear, table);

    std::int64_t tokens = 0;
    for (std::size_t i = 0; i < plan.prefill.size(); ++i) {
      ASSERT_EQ(plan.prefill[i].request, state.prefill[i].request);
      ASSERT_GT(plan.prefill[i].tokens, 0);
      ASSERT_LE(plan.prefill[i].tokens, state.prefill[i].remaining);
      tokens += plan.prefill[i].tokens;
    }
    const auto decodes = static_cast<std::int64_t>(state.decode.size());
    ASSERT_EQ(plan.load.rows, tokens + decodes);
    ASSERT_LE(plan.load.rows, std::max(decodes, policy.max_rows));
    ASSERT_GE(plan.padded_rows, plan.load.rows);
    ASSERT_LT(plan.kernel, table.kernels().size());
    ASSERT_EQ(plan.empty(), state.prefill.empty() && state.decode.empty());
    if (decodes == 0 && !state.prefill.empty()) {
      ASSERT_GT(tokens, 0);
    }
  }
}

}  // namespace
}  // namespace tensorforge::sched
