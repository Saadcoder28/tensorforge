#include "tensorforge/sched/simulator.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>

#include "tensorforge/error.h"

namespace tensorforge::sched {
namespace {

// The standard's distributions may differ between libraries, so samples are derived by hand.
class Random {
 public:
  explicit Random(std::uint64_t seed) : engine_(seed) {}

  double uniform() { return (static_cast<double>(engine_() >> 11) + 0.5) * 0x1p-53; }  // (0, 1)
  double exponential(double rate) { return -std::log(uniform()) / rate; }
  double normal() {  // Box-Muller
    const double radius = std::sqrt(-2.0 * std::log(uniform()));
    return radius * std::cos(2.0 * std::numbers::pi * uniform());
  }

 private:
  std::mt19937_64 engine_;
};

struct Running {
  RequestId id;
  std::int64_t prefilled = 0;
  std::int64_t generated = 0;
  double first_token = 0;
  double last_token = 0;
};

}  // namespace

std::vector<SimulatedRequest> make_workload(const WorkloadOptions& options) {
  check(options.requests >= 0 && options.rate > 0 && options.prompt_median > 0 &&
            options.output_median > 0 && options.max_tokens > 0,
        "make_workload: invalid options");
  Random random(options.seed);
  const auto length = [&](double median, double sigma) {
    const double tokens = median * std::exp(sigma * random.normal());
    const double limited = std::clamp(tokens, 1.0, static_cast<double>(options.max_tokens));
    return static_cast<std::int64_t>(std::llround(limited));
  };
  std::vector<SimulatedRequest> workload;
  double now = 0;
  for (std::int64_t i = 0; i < options.requests; ++i) {
    now += random.exponential(options.rate);
    const std::int64_t prompt = length(options.prompt_median, options.prompt_sigma);
    const std::int64_t output = length(options.output_median, options.output_sigma);
    workload.push_back({now, prompt, output});
  }
  return workload;
}

Percentiles percentiles(std::vector<double> values) {
  if (values.empty()) return {};
  std::sort(values.begin(), values.end());
  const auto at = [&](double fraction) {
    const auto rank =
        static_cast<std::size_t>(std::ceil(fraction * static_cast<double>(values.size())));
    return values[std::max<std::size_t>(rank, 1) - 1];
  };
  return {at(0.50), at(0.95), at(0.99)};
}

SimulationResult simulate(std::span<const SimulatedRequest> workload,
                          const SimulationOptions& options, const LatencyFunction& truth,
                          const LatencyModel& chunk_model, const LatencyModel& kernel_model) {
  check(options.max_running > 0, "simulate: max_running must be positive");
  check(std::is_sorted(workload.begin(), workload.end(),
                       [](const auto& a, const auto& b) { return a.arrival < b.arrival; }),
        "simulate: requests must be sorted by arrival");
  for (const SimulatedRequest& request : workload) {
    check(request.prompt_tokens > 0 && request.output_tokens > 0, "simulate: empty request");
    check(request.prompt_tokens + request.output_tokens <= options.cache_tokens,
          "simulate: a request can never fit in the cache");
  }

  SimulationResult result;
  Random noise(options.noise_seed);
  std::vector<Running> running;  // In admission order, which is also arrival order.
  std::vector<double> first_token_times;
  std::vector<double> intervals;
  std::size_t next = 0;
  std::int64_t reserved = 0;
  std::int64_t waited = 0;
  std::int64_t output_tokens = 0;
  double error = 0;
  double now = 0;

  const auto spec = [&](const Running& request) -> const SimulatedRequest& {
    return workload[static_cast<std::size_t>(request.id)];
  };
  const auto size = [](const SimulatedRequest& request) {
    return request.prompt_tokens + request.output_tokens;
  };

  while (true) {
    // Strictly first come, first served: a large request at the head blocks smaller ones behind it.
    while (next < workload.size() && workload[next].arrival <= now &&
           static_cast<std::int64_t>(running.size()) < options.max_running &&
           reserved + size(workload[next]) <= options.cache_tokens) {
      reserved += size(workload[next]);
      running.push_back({.id = static_cast<RequestId>(next)});
      ++next;
    }
    if (running.empty()) {
      if (next == workload.size()) break;
      now = workload[next].arrival;
      continue;
    }

    const double factor = options.noise > 0 ? std::exp(options.noise * noise.normal()) : 1.0;
    QueueState state;
    state.iterations_without_prefill = waited;
    for (const Running& request : running) {
      const std::int64_t remaining = spec(request).prompt_tokens - request.prefilled;
      if (remaining > 0) {
        state.prefill.push_back({request.id, remaining, request.prefilled});
        continue;
      }
      // Tokens may run ahead of schedule and spend the saved time later.
      const double due =
          request.first_token + options.token_target * static_cast<double>(request.generated);
      const double slack = (due - now) / (options.reveal_noise ? factor : 1.0);
      state.decode.push_back({request.id, request.prefilled + request.generated - 1, slack});
    }

    const Plan plan = plan_iteration(state, options.policy, chunk_model, kernel_model);
    const double actual = factor * truth(plan.kernel, {plan.padded_rows, plan.load.context});
    const double predicted = plan.predicted_seconds * (options.reveal_noise ? factor : 1.0);
    check(actual > 0, "simulate: durations must be positive");
    error += std::abs(predicted - actual) / actual;
    now += actual;
    ++result.iterations;
    waited = !state.prefill.empty() && plan.prefill.empty() ? waited + 1 : 0;

    auto chunk = plan.prefill.begin();
    for (Running& request : running) {
      if (request.prefilled == spec(request).prompt_tokens) {
        intervals.push_back(now - request.last_token);
        ++request.generated;
        request.last_token = now;
      } else if (chunk != plan.prefill.end() && chunk->request == request.id) {
        request.prefilled += chunk->tokens;
        ++chunk;
        if (request.prefilled == spec(request).prompt_tokens) {  // The last chunk yields a token.
          request.generated = 1;
          request.first_token = request.last_token = now;
        }
      }
    }

    std::erase_if(running, [&](const Running& request) {
      const SimulatedRequest& target = spec(request);
      if (request.generated < target.output_tokens) return false;
      const double first = request.first_token - target.arrival;
      const double per_token = request.generated > 1
                                   ? (request.last_token - request.first_token) /
                                         static_cast<double>(request.generated - 1)
                                   : 0.0;
      // Allows for rounding when every token arrives exactly on time.
      constexpr double kTolerance = 1e-9;
      if (first <= options.first_token_target + kTolerance &&
          per_token <= options.token_target + kTolerance) {
        ++result.met_targets;
      }
      first_token_times.push_back(first);
      output_tokens += request.generated;
      reserved -= size(target);
      ++result.completed;
      return true;
    });
  }

  result.duration = now;
  if (now > 0) {
    result.goodput = static_cast<double>(result.met_targets) / now;
    result.output_tokens_per_second = static_cast<double>(output_tokens) / now;
  }
  if (result.iterations > 0) {
    result.mean_prediction_error = error / static_cast<double>(result.iterations);
  }
  result.first_token = percentiles(std::move(first_token_times));
  result.token_interval = percentiles(std::move(intervals));
  return result;
}

}  // namespace tensorforge::sched
