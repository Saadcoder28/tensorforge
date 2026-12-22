#include "tensorforge/sched/linear_profile.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <string>

#include "tensorforge/cpu/cpu_backend.h"
#include "tensorforge/error.h"

namespace tensorforge::sched {
namespace {

TEST(LinearProfileTest, GroupsTheProductsOfAModelByShape) {
  ModelConfig config;
  config.hidden_size = 576;
  config.intermediate_size = 1536;
  config.layers = 30;
  config.heads = 9;
  config.kv_heads = 3;
  config.head_dim = 64;
  // The query projection and the attention output share a shape, as do key and value.
  EXPECT_EQ(
      linear_shapes(config),
      (std::vector<LinearShape>{{576, 576, 60}, {576, 192, 60}, {576, 1536, 60}, {1536, 576, 30}}));
}

TEST(LinearProfileTest, SamplesBothSidesOfEachStep) {
  EXPECT_EQ(profile_rows(129),
            (std::vector<std::int64_t>{1, 2, 4, 8, 16, 32, 48, 63, 64, 65, 128, 129}));
  EXPECT_EQ(profile_rows(64).back(), 64);
  EXPECT_THROW(profile_rows(63), Error);
}

TEST(LinearProfileTest, MeasuresEveryKernelShapeAndRowCount) {
  cpu::CpuBackend backend(1);
  const std::vector<LinearShape> shapes = {{8, 16, 3}, {16, 8, 1}};
  const std::vector<std::int64_t> rows = {1, 5};
  int calls = 0;
  backend.set_observer([&](const KernelEvent&) { ++calls; });
  int rounds = 0;
  MeasureOptions options;
  options.rounds = 3;
  options.sample_seconds = 1e-6;
  options.on_round = [&](int round) { rounds = round; };
  const auto timings = measure_linear(backend, shapes, rows, options);
  ASSERT_EQ(timings.size(), 2u * 2u * 2u);
  EXPECT_EQ(rounds, 3);
  EXPECT_GE(calls, 8 * 4);  // Three rounds and the warm-up.
  EXPECT_EQ(timings.front().kernel, "tiled");
  EXPECT_EQ(timings.back().kernel, "reference");
  EXPECT_EQ(backend.selected_variant(Op::kLinear), "tiled");
  for (const LinearTiming& timing : timings) {
    EXPECT_GT(timing.p10, 0);
    EXPECT_LE(timing.p10, timing.median);
    EXPECT_LE(timing.median, timing.p90);
  }
  options.kernels = {"missing"};
  EXPECT_THROW(measure_linear(backend, shapes, rows, options), Error);
}

const std::vector<LinearTiming> kTimings = {
    {"a", {8, 16, 3}, 1, 1e-3, 9e-4, 2e-3}, {"a", {8, 16, 3}, 64, 4e-3, 3e-3, 5e-3},
    {"a", {16, 8, 1}, 1, 5e-3, 4e-3, 6e-3}, {"a", {16, 8, 1}, 64, 7e-3, 6e-3, 8e-3},
    {"b", {8, 16, 3}, 1, 2e-3, 1e-3, 3e-3}, {"b", {8, 16, 3}, 64, 2e-3, 1e-3, 3e-3},
    {"b", {16, 8, 1}, 1, 1e-2, 9e-3, 2e-2}, {"b", {16, 8, 1}, 64, 1e-2, 9e-3, 2e-2}};

TEST(LinearProfileTest, AddsUpAForwardPass) {
  const LatencyTable table = linear_latency_table(kTimings);
  EXPECT_NEAR(table.seconds(0, {1, 0}), 3 * 1e-3 + 5e-3, 1e-12);
  EXPECT_NEAR(table.seconds(0, {64, 0}), 3 * 4e-3 + 7e-3, 1e-12);
  EXPECT_NEAR(table.seconds(1, {64, 5000}), 3 * 2e-3 + 1e-2, 1e-12);
  EXPECT_EQ(table.fastest_kernel({1, 0}), 0u);
  EXPECT_EQ(table.fastest_kernel({64, 0}), 1u);
}

TEST(LinearProfileTest, RejectsAnIncompleteOrRepeatedGrid) {
  EXPECT_THROW(linear_latency_table(std::span(kTimings).first(7)), Error);
  std::vector<LinearTiming> repeated = kTimings;
  repeated.push_back(kTimings.back());
  EXPECT_THROW(linear_latency_table(repeated), Error);
}

TEST(LinearProfileTest, SurvivesTheTripThroughText) {
  const auto parsed = timings_from_csv("# a comment\n" + to_csv(kTimings));
  ASSERT_EQ(parsed.size(), kTimings.size());
  for (std::size_t i = 0; i < parsed.size(); ++i) {
    EXPECT_EQ(parsed[i].kernel, kTimings[i].kernel);
    EXPECT_EQ(parsed[i].shape, kTimings[i].shape);
    EXPECT_EQ(parsed[i].rows, kTimings[i].rows);
    EXPECT_NEAR(parsed[i].median, kTimings[i].median, 1e-10);
    EXPECT_NEAR(parsed[i].p90, kTimings[i].p90, 1e-10);
  }
}

TEST(LinearProfileTest, RejectsMalformedText) {
  const std::string header = to_csv({});
  for (const char* line : {"", "a,1,2,3,4,5,6\n", "a,1,2,3,4,5,6,7,8\n", ",1,2,3,4,5,6,7\n",
                           "a,1,2,3,4,x,6,7\n", "a,1,0,3,4,5,6,7\n", "a,1,2,3,4,nan,6,7\n"}) {
    EXPECT_THROW(timings_from_csv(header + line), Error) << line;
  }
  EXPECT_THROW(timings_from_csv("a,1,2,3,4,5,6,7\n"), Error);  // No header.
}

}  // namespace
}  // namespace tensorforge::sched
