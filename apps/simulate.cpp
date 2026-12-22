// Compares scheduling policies in simulation. See --help.
//
// The built-in latency profiles are invented. They test the scheduler's logic and show how a result
// would look; they say nothing about real hardware. --profile-file reads measured timings.

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "tensorforge/error.h"
#include "tensorforge/sched/linear_profile.h"
#include "tensorforge/sched/simulator.h"
#include "tensorforge/thread_pool.h"

namespace {

using namespace tensorforge;
using namespace tensorforge::sched;

constexpr const char* kUsage = R"(Usage: tensorforge-simulate [options]

  --profile NAME   stepped: three kernels with different tile sizes and set-up costs (default)
                   dips:    as stepped, but batches off the 64-row grid also cost 5 ms more, so
                            a larger batch can be faster than a smaller one
                   smooth:  one kernel without steps, where no policy should gain from them
  --profile-file F Use timings measured by tensorforge-profile instead. They cover matrix products
                   only, so the gain from choosing kernels comes out too high
  --rates A,B,...  Requests per second. Default 4,5,6,6.5,7,7.5,8,9
  --ttft-target X  Seconds to the first token. Default 1
  --itl-target X   Mean seconds per token after it. Default 0.03
  --requests N     Requests per run. Default 600
  --seeds N        Workloads per rate. Default 5
  --noise X        Spread of iteration times. Default 0.03

Prints CSV to stdout: one row per policy and arrival rate, averaged over the seeds. Prints the best
goodput of each policy over all rates to stderr.
)";

struct Profile {
  std::vector<std::string> kernels;
  LatencyFunction seconds;
};

double tiled(std::int64_t rows, std::int64_t tile, double per_row) {
  return static_cast<double>((rows + tile - 1) / tile * tile) * per_row;
}

Profile make_profile(std::string_view name) {
  // Reading the weights once costs `weights` however many rows share them. Attention then reads
  // each cached token of the batch.
  constexpr double kWeights = 8e-3;
  constexpr double kPerContextToken = 1e-7;
  const auto shared = [](const Load& load) {
    return kWeights + kPerContextToken * static_cast<double>(load.context);
  };
  if (name == "stepped" || name == "dips") {
    const double misaligned = name == "dips" ? 5e-3 : 0.0;
    return {{"small", "tile64", "tile256"},
            [shared, misaligned](std::size_t kernel, const Load& load) {
              if (kernel == 0) return shared(load) + tiled(load.rows, 1, 1.6e-4);
              const double penalty = load.rows % 64 == 0 ? 0.0 : misaligned;
              if (kernel == 1) return shared(load) + penalty + 1e-3 + tiled(load.rows, 64, 1.0e-4);
              return shared(load) + penalty + 2e-3 + tiled(load.rows, 256, 0.7e-4);
            }};
  }
  check(name == "smooth", "unknown profile " + std::string(name));
  return {{"smooth"}, [shared](std::size_t, const Load& load) {
            return shared(load) + tiled(load.rows, 1, 1.0e-4);
          }};
}

struct Contender {
  std::string name;
  SimulationOptions options;
  const LatencyModel* chunk_model;
  const LatencyModel* kernel_model;
};

// Mean over `seeds` runs. Every policy sees the same workloads and the same noise.
SimulationResult average(const Contender& contender, double rate, std::int64_t requests, int seeds,
                         const LatencyFunction& truth) {
  SimulationResult mean;
  const double share = 1.0 / seeds;
  for (int seed = 0; seed < seeds; ++seed) {
    const auto workload = make_workload({.requests = requests,
                                         .rate = rate,
                                         .prompt_sigma = 0.8,
                                         .output_sigma = 0.6,
                                         .seed = static_cast<std::uint64_t>(seed)});
    SimulationOptions options = contender.options;
    options.noise_seed = static_cast<std::uint64_t>(seed) + 1000;
    const SimulationResult result =
        simulate(workload, options, truth, *contender.chunk_model, *contender.kernel_model);
    mean.goodput += share * result.goodput;
    mean.first_token.p50 += share * result.first_token.p50;
    mean.first_token.p99 += share * result.first_token.p99;
    mean.token_interval.p50 += share * result.token_interval.p50;
    mean.token_interval.p99 += share * result.token_interval.p99;
    mean.mean_prediction_error += share * result.mean_prediction_error;
  }
  return mean;
}

template <typename T>
T parse_value(std::string_view option, const std::string& text) {
  T value{};
  if constexpr (std::is_floating_point_v<T>) {
    std::size_t used = 0;
    try {
      value = static_cast<T>(std::stod(text, &used));
    } catch (const std::exception&) {
    }
    check(used > 0 && used == text.size() && std::isfinite(value) && value >= 0,
          std::string(option) + ": invalid value " + text);
  } else {
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    check(error == std::errc() && end == text.data() + text.size() && value > 0,
          std::string(option) + ": invalid value " + text);
  }
  return value;
}

std::vector<double> parse_list(std::string_view option, const std::string& text) {
  std::vector<double> values;
  for (std::size_t begin = 0; begin <= text.size();) {
    const std::size_t end = std::min(text.find(',', begin), text.size());
    values.push_back(parse_value<double>(option, text.substr(begin, end - begin)));
    check(values.back() > 0, std::string(option) + ": values must be positive");
    begin = end + 1;
  }
  return values;
}

LatencyTable read_table(const std::string& path) {
  std::ifstream file(path);
  check(file.good(), "cannot open " + path);
  const std::string text{std::istreambuf_iterator<char>(file), {}};
  return linear_latency_table(timings_from_csv(text));
}

int run(int argc, char** argv) {
  std::string profile_name = "stepped";
  std::string profile_file;
  std::vector<double> rates = {4, 5, 6, 6.5, 7, 7.5, 8, 9};
  double first_token_target = 1.0;
  double token_target = 0.03;
  std::int64_t requests = 600;
  int seeds = 5;
  double noise = 0.03;
  for (int i = 1; i < argc; ++i) {
    const std::string_view option = argv[i];
    if (option == "--help" || option == "-h") {
      std::cout << kUsage;
      return 0;
    }
    check(i + 1 < argc, "unknown option or missing value: " + std::string(option));
    const std::string value = argv[++i];
    if (option == "--profile") {
      profile_name = value;
    } else if (option == "--profile-file") {
      profile_file = value;
    } else if (option == "--rates") {
      rates = parse_list(option, value);
    } else if (option == "--ttft-target") {
      first_token_target = parse_value<double>(option, value);
    } else if (option == "--itl-target") {
      token_target = parse_value<double>(option, value);
    } else if (option == "--requests") {
      requests = parse_value<std::int64_t>(option, value);
    } else if (option == "--seeds") {
      seeds = parse_value<int>(option, value);
    } else if (option == "--noise") {
      noise = parse_value<double>(option, value);
    } else {
      throw Error("unknown option " + std::string(option));
    }
  }

  // A measured table stands for the truth, too: between its points it interpolates.
  std::optional<LatencyTable> measured;
  if (!profile_file.empty()) measured = read_table(profile_file);
  const Profile profile = measured
                              ? Profile{{measured->kernels().begin(), measured->kernels().end()},
                                        [&](std::size_t kernel, const Load& load) {
                                          return measured->seconds(kernel, load);
                                        }}
                              : make_profile(profile_name);
  // The planner's table samples an invented profile the way tensorforge-profile would.
  const std::vector<std::int64_t> rows =
      measured ? std::vector(measured->candidate_rows().begin(), measured->candidate_rows().end())
               : profile_rows(2049);
  const std::vector<std::int64_t> context = {0, 25'000, 50'000, 100'000};
  const LatencyTable table(profile.kernels, rows, context, profile.seconds);
  const LatencyTable monotone = table.running_maximum();
  const LinearModel linear(table, context);
  // Every row count is measured, and the noise is known too.
  std::vector<std::int64_t> every_row(static_cast<std::size_t>(rows.back()));
  for (std::size_t i = 0; i < every_row.size(); ++i) {
    every_row[i] = static_cast<std::int64_t>(i) + 1;
  }
  const LatencyTable exact(profile.kernels, every_row, context, profile.seconds);

  SimulationOptions base{.cache_tokens = 60'000,
                         .first_token_target = first_token_target,
                         .token_target = token_target,
                         .noise = noise};
  std::vector<Contender> contenders;
  const auto add = [&](std::string name, Policy policy, const LatencyModel& chunk,
                       const LatencyModel& kernel, bool reveal = false) {
    SimulationOptions options = base;
    options.policy = policy;
    options.reveal_noise = reveal;
    contenders.push_back({std::move(name), options, &chunk, &kernel});
  };
  // Fixed budgets are reported one by one. The "tuned" baseline is the best of them at each rate.
  for (std::int64_t budget : {100, 200, 300, 400, 600, 800, 1200}) {
    for (std::int64_t alignment : {1, 64}) {
      add((alignment == 1 ? "fixed-" : "fixed64-") + std::to_string(budget),
          {.chunk = ChunkRule::kFixedBudget,
           .kernel = KernelRule::kFastest,
           .token_budget = budget,
           .alignment = alignment},
          table, table);
    }
  }
  add("linear", {.kernel = KernelRule::kFastest}, linear, table);
  add("linear64", {.kernel = KernelRule::kFastest, .alignment = 64}, linear, table);
  add("monotone-table", {.kernel = KernelRule::kFastest}, monotone, table);
  add("one-kernel", {.kernel = KernelRule::kFirst}, table, table);
  add("joint-no-padding", {.padding = false}, table, table);
  add("joint", {}, table, table);
  add("oracle", {}, exact, exact, /*reveal=*/true);

  std::vector<SimulationResult> results(rates.size() * contenders.size());
  ThreadPool pool;
  pool.parallel_for(
      0, static_cast<std::int64_t>(results.size()), 1, [&](std::int64_t begin, std::int64_t end) {
        for (auto i = static_cast<std::size_t>(begin); i < static_cast<std::size_t>(end); ++i) {
          results[i] = average(contenders[i % contenders.size()], rates[i / contenders.size()],
                               requests, seeds, profile.seconds);
        }
      });

  std::printf(
      "policy,rate,goodput,ttft_p50_ms,ttft_p99_ms,itl_p50_ms,itl_p99_ms,prediction_error\n");
  std::vector<std::size_t> best(contenders.size());  // Index into results, per policy.
  for (std::size_t i = 0; i < results.size(); ++i) {
    const std::size_t policy = i % contenders.size();
    const SimulationResult& r = results[i];
    if (i < contenders.size() || r.goodput > results[best[policy]].goodput) best[policy] = i;
    std::printf("%s,%g,%.3f,%.1f,%.1f,%.2f,%.2f,%.4f\n", contenders[policy].name.c_str(),
                rates[i / contenders.size()], r.goodput, 1e3 * r.first_token.p50,
                1e3 * r.first_token.p99, 1e3 * r.token_interval.p50, 1e3 * r.token_interval.p99,
                r.mean_prediction_error);
  }
  std::fprintf(stderr, "best goodput over all rates, %s profile \"%s\"\n",
               measured ? "measured" : "invented",
               (measured ? profile_file : profile_name).c_str());
  for (std::size_t policy = 0; policy < contenders.size(); ++policy) {
    std::fprintf(stderr, "  %-18s %6.3f requests/s at rate %g\n", contenders[policy].name.c_str(),
                 results[best[policy]].goodput, rates[best[policy] / contenders.size()]);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
}
