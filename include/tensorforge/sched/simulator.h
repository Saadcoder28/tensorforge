#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "tensorforge/sched/latency_model.h"
#include "tensorforge/sched/planner.h"

namespace tensorforge::sched {

struct SimulatedRequest {
  double arrival = 0;  // Seconds. Requests must be sorted by it.
  std::int64_t prompt_tokens = 0;
  std::int64_t output_tokens = 0;
};

struct WorkloadOptions {
  std::int64_t requests = 1000;
  double rate = 1.0;  // Mean arrivals per second, as a Poisson process.
  // Log-normal lengths: `sigma` is the standard deviation of the logarithm.
  double prompt_median = 512;
  double prompt_sigma = 1.0;
  double output_median = 128;
  double output_sigma = 0.8;
  std::int64_t max_tokens = 4096;  // Limit for a prompt and for an output.
  std::uint64_t seed = 0;
};

// Open-loop arrivals: requests keep coming however slow the engine is, as real users do. The same
// options give the same workload on every platform.
std::vector<SimulatedRequest> make_workload(const WorkloadOptions& options);

struct SimulationOptions {
  Policy policy = {};
  std::int64_t max_running = 128;
  std::int64_t cache_tokens = 100'000;  // KV cache capacity. Admission reserves prompt + output.
  double first_token_target = 1.0;      // Seconds from arrival to the first token.
  double token_target = 0.05;           // Mean seconds per token after the first.
  // Each iteration's true duration is multiplied by exp(noise * normal sample).
  double noise = 0.0;
  std::uint64_t noise_seed = 0;
  // Tell the planner each iteration's noise in advance. Only for an oracle.
  bool reveal_noise = false;
};

struct Percentiles {
  double p50 = 0;
  double p95 = 0;
  double p99 = 0;
};
// Nearest-rank percentiles. All zero if there are no values.
Percentiles percentiles(std::vector<double> values);

struct SimulationResult {
  std::int64_t completed = 0;
  std::int64_t met_targets = 0;  // Requests that met both latency targets.
  double duration = 0;           // Until the last request finished.
  double goodput = 0;            // met_targets / duration
  double output_tokens_per_second = 0;
  Percentiles first_token;     // Per request.
  Percentiles token_interval;  // Every gap between consecutive tokens of one request.
  std::int64_t iterations = 0;
  double mean_prediction_error = 0;  // Mean of |predicted - actual| / actual.
};

// Runs a workload through the planner against a virtual clock. `truth` gives real durations, and
// the planner sees only its models.
SimulationResult simulate(std::span<const SimulatedRequest> workload,
                          const SimulationOptions& options, const LatencyFunction& truth,
                          const LatencyModel& chunk_model, const LatencyModel& kernel_model);

}  // namespace tensorforge::sched
