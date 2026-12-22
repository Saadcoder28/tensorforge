#pragma once

#include <functional>
#include <span>
#include <vector>

#include "tensorforge/backend.h"
#include "tensorforge/sched/linear_profile.h"

namespace tensorforge::sched {

// One thing to time.
struct SamplePoint {
  std::function<void()> prepare;  // Not timed.
  std::function<void()> call;
};

struct Quantiles {
  double median = 0;  // Seconds per call.
  double p10 = 0;
  double p90 = 0;
};

// Times every point `rounds` times, as MeasureOptions describes.
std::vector<Quantiles> sample_points(Backend& backend, std::span<const SamplePoint> points,
                                     const MeasureOptions& options);

}  // namespace tensorforge::sched
