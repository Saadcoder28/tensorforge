#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "tensorforge/backend.h"
#include "tensorforge/model_config.h"
#include "tensorforge/sched/latency_model.h"

// Measures how long a model's matrix products take with each kernel, and turns the result into a
// latency table for the planner. Any backend can be measured.
namespace tensorforge::sched {

// The products of one shape in one forward pass.
struct LinearShape {
  std::int64_t in_dim = 0;
  std::int64_t out_dim = 0;
  std::int64_t calls = 0;
  bool operator==(const LinearShape&) const = default;
};

struct LinearTiming {
  std::string kernel;
  LinearShape shape;
  std::int64_t rows = 0;
  double median = 0;  // Seconds per call.
  double p10 = 0;
  double p90 = 0;
};

// The matrix products inside the layers, grouped by shape. The output projection is left out: it
// runs only on rows that need logits, a number that a Load does not contain.
std::vector<LinearShape> linear_shapes(const ModelConfig& config);

// Row counts on both sides of every multiple of 64 up to `max_rows`, where the time of a tiled
// kernel jumps, and the small counts that decoding alone produces. max_rows must be at least 64.
std::vector<std::int64_t> profile_rows(std::int64_t max_rows);

struct MeasureOptions {
  std::vector<std::string> kernels;  // Empty means every variant of the backend.
  int rounds = 15;                   // Samples per point.
  double sample_seconds = 2e-4;      // Calls are repeated until one sample takes this long.
  // Called after each round, for progress output.
  std::function<void(int round)> on_round = {};
};

// Times every kernel, shape and row count. A round visits all points once, so a change in clock
// speed or load during the run spreads over all of them instead of distorting a few. Selects the
// backend's default linear variant when it is done.
std::vector<LinearTiming> measure_linear(Backend& backend, std::span<const LinearShape> shapes,
                                         std::span<const std::int64_t> rows,
                                         const MeasureOptions& options = {});

// Text form, one timing per line. Lines that start with # are comments.
std::string to_csv(std::span<const LinearTiming> timings);
std::vector<LinearTiming> timings_from_csv(std::string_view text);

// Seconds that the matrix products of a whole forward pass take, by kernel and rows. The context
// has no influence, because attention is not part of the measurement. The time of an iteration is
// therefore underestimated, and the relative difference between kernels is overestimated.
LatencyTable linear_latency_table(std::span<const LinearTiming> timings);

}  // namespace tensorforge::sched
