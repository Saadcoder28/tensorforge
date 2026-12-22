#include "tensorforge/sched/attention_profile.h"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <utility>

#include "sched/sampling.h"
#include "tensorforge/error.h"

namespace tensorforge::sched {
namespace {

constexpr std::int64_t kBlockTokens = 32;

std::int64_t blocks_for(const AttentionLoad& load) {
  return (load.context + kBlockTokens - 1) / kBlockTokens;
}

Tensor random_values(Backend& backend, Shape shape, std::uint32_t seed) {
  const Tensor host = make_host_tensor(DType::kF32, std::move(shape));
  std::mt19937 random(seed);
  for (float& value : host.host<float>()) value = static_cast<float>(random() % 2001) / 1e3f - 1;
  return backend.upload(host);
}

}  // namespace

std::vector<AttentionLoad> attention_loads() {
  std::vector<AttentionLoad> loads;
  for (std::int64_t context : {128, 512, 1024, 2048, 4096}) {
    for (std::int64_t sequences : {1, 4, 16, 64}) loads.push_back({sequences, 1, context});
    for (std::int64_t rows : {2, 4, 8, 16, 32, 64, 128, 256, 512}) {
      if (rows <= context) loads.push_back({1, rows, context});
    }
  }
  return loads;
}

std::vector<AttentionTiming> measure_attention(Backend& backend, const ModelConfig& config,
                                               std::span<const AttentionLoad> loads,
                                               const MeasureOptions& options) {
  check(!loads.empty(), "measure_attention: nothing to measure");
  std::int64_t max_rows = 0;
  std::int64_t max_blocks = 0;
  for (const AttentionLoad& load : loads) {
    check(load.sequences > 0 && load.rows > 0 && load.rows <= load.context,
          "measure_attention: invalid load");
    max_rows = std::max(max_rows, load.sequences * load.rows);
    max_blocks = std::max(max_blocks, load.sequences * blocks_for(load));
  }
  const Shape cache_shape = {max_blocks * kBlockTokens, config.kv_heads, config.head_dim};
  const Tensor q = random_values(backend, {max_rows, config.heads, config.head_dim}, 1);
  const Tensor k = random_values(backend, cache_shape, 2);
  const Tensor v = random_values(backend, cache_shape, 3);
  const Tensor out = backend.allocate(DType::kF32, q.shape());

  std::vector<std::int32_t> blocks(static_cast<std::size_t>(max_blocks));
  std::iota(blocks.begin(), blocks.end(), 0);
  std::shuffle(blocks.begin(), blocks.end(), std::mt19937(4));

  std::vector<std::string> kernels = options.kernels;
  if (kernels.empty()) {
    for (std::string_view name : backend.variants(Op::kAttention)) kernels.emplace_back(name);
  }
  std::vector<AttentionTiming> timings;
  std::vector<SamplePoint> points;
  for (const std::string& kernel : kernels) {
    for (const AttentionLoad& load : loads) {
      timings.push_back({kernel, load});
      std::vector<AttentionSequence> sequences;
      const auto count = static_cast<std::size_t>(blocks_for(load));
      for (std::size_t i = 0; i < static_cast<std::size_t>(load.sequences); ++i) {
        sequences.push_back({load.rows, load.context, std::span(blocks).subspan(i * count, count)});
      }
      const std::int64_t rows = load.sequences * load.rows;
      points.push_back({[&backend, kernel] { backend.select_variant(Op::kAttention, kernel); },
                        [&backend, k, v, query = q.slice(0, rows), result = out.slice(0, rows),
                         sequences = std::move(sequences)] {
                          backend.attention(query, k, v, {sequences, kBlockTokens}, result);
                        }});
    }
  }
  const std::vector<Quantiles> quantiles = sample_points(backend, points, options);
  backend.select_variant(Op::kAttention, backend.variants(Op::kAttention).front());
  for (std::size_t i = 0; i < timings.size(); ++i) {
    timings[i].median = quantiles[i].median;
    timings[i].p10 = quantiles[i].p10;
    timings[i].p90 = quantiles[i].p90;
  }
  return timings;
}

std::string to_csv(std::span<const AttentionTiming> timings) {
  std::string text = "kernel,sequences,rows,context,median_us,p10_us,p90_us\n";
  for (const AttentionTiming& t : timings) {
    char numbers[160];
    std::snprintf(numbers, sizeof(numbers), ",%lld,%lld,%lld,%.4f,%.4f,%.4f\n",
                  static_cast<long long>(t.load.sequences), static_cast<long long>(t.load.rows),
                  static_cast<long long>(t.load.context), 1e6 * t.median, 1e6 * t.p10, 1e6 * t.p90);
    text += t.kernel + numbers;
  }
  return text;
}

}  // namespace tensorforge::sched
