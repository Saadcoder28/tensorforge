#include "sched/sampling.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>

#include "tensorforge/error.h"

namespace tensorforge::sched {
namespace {

// Seconds that `calls` consecutive calls take, including the wait for the device.
double time_calls(Backend& backend, const SamplePoint& point, std::int64_t calls) {
  backend.synchronize();
  const auto start = std::chrono::steady_clock::now();
  for (std::int64_t i = 0; i < calls; ++i) point.call();
  backend.synchronize();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// The nearest sample to a quantile of an ascending list.
double quantile(const std::vector<double>& sorted, double q) {
  return sorted[static_cast<std::size_t>(std::lround(q * static_cast<double>(sorted.size() - 1)))];
}

}  // namespace

std::vector<Quantiles> sample_points(Backend& backend, std::span<const SamplePoint> points,
                                     const MeasureOptions& options) {
  check(options.rounds > 0, "sample_points: needs at least one round");
  std::vector<std::int64_t> calls(points.size(), 1);  // Per sample.
  std::vector<std::vector<double>> samples(points.size());
  // Round 0 warms up and finds how many calls make a sample. It is not recorded.
  for (int round = 0; round <= options.rounds; ++round) {
    for (std::size_t i = 0; i < points.size(); ++i) {
      points[i].prepare();
      if (round == 0) {
        while (time_calls(backend, points[i], calls[i]) < options.sample_seconds) calls[i] *= 2;
      } else {
        samples[i].push_back(time_calls(backend, points[i], calls[i]) /
                             static_cast<double>(calls[i]));
      }
    }
    if (round > 0 && options.on_round) options.on_round(round);
  }

  std::vector<Quantiles> result;
  for (std::vector<double>& list : samples) {
    std::sort(list.begin(), list.end());
    result.push_back({quantile(list, 0.5), quantile(list, 0.1), quantile(list, 0.9)});
  }
  return result;
}

}  // namespace tensorforge::sched
