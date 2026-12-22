#include "tensorforge/sched/attention_profile.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

#include "tensorforge/cpu/cpu_backend.h"
#include "tensorforge/error.h"

namespace tensorforge::sched {
namespace {

ModelConfig small_config() {
  ModelConfig config;
  config.heads = 4;
  config.kv_heads = 2;
  config.head_dim = 8;
  return config;
}

TEST(AttentionProfileTest, LoadsCoverDecodingAndPrompts) {
  const auto loads = attention_loads();
  EXPECT_EQ(std::ranges::count(loads, AttentionLoad{64, 1, 4096}), 1);
  EXPECT_EQ(std::ranges::count(loads, AttentionLoad{1, 512, 512}), 1);
  for (const AttentionLoad& load : loads) EXPECT_LE(load.rows, load.context);
}

TEST(AttentionProfileTest, TimesEveryKernelOnTheRequestedLoads) {
  cpu::CpuBackend backend(1);
  const std::vector<AttentionLoad> loads = {{3, 1, 40}, {1, 33, 70}};
  std::vector<KernelEvent> events;
  backend.set_observer([&](const KernelEvent& event) { events.push_back(event); });
  MeasureOptions options;
  options.rounds = 2;
  options.sample_seconds = 1e-9;
  const auto timings = measure_attention(backend, small_config(), loads, options);

  const std::size_t kernels = backend.variants(Op::kAttention).size();
  ASSERT_EQ(timings.size(), 2 * kernels);
  ASSERT_EQ(events.size(), 3 * timings.size());  // The warm-up and two rounds.
  for (std::size_t i = 0; i < events.size(); ++i) {
    const AttentionTiming& timing = timings[i % timings.size()];
    EXPECT_EQ(events[i].op, Op::kAttention);
    EXPECT_EQ(events[i].variant, timing.kernel);
    EXPECT_EQ(events[i].rows, timing.load.sequences * timing.load.rows);
    EXPECT_GT(timing.p10, 0);
    EXPECT_LE(timing.p10, timing.median);
    EXPECT_LE(timing.median, timing.p90);
  }
  const std::vector<AttentionLoad> impossible = {{1, 5, 4}};
  EXPECT_THROW(measure_attention(backend, small_config(), impossible, options), Error);
}

TEST(AttentionProfileTest, WritesOneLinePerTiming) {
  const std::vector<AttentionTiming> timings = {{"online", {2, 1, 128}, 5e-6, 4e-6, 7e-6}};
  EXPECT_EQ(to_csv(timings),
            "kernel,sequences,rows,context,median_us,p10_us,p90_us\n"
            "online,2,1,128,5.0000,4.0000,7.0000\n");
}

}  // namespace
}  // namespace tensorforge::sched
