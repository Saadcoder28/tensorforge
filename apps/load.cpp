// Measures a running server under open-loop traffic. See --help.

#include "tensorforge/server/load.h"

#include <charconv>
#include <cstdio>
#include <exception>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "tensorforge/error.h"

namespace {

using namespace tensorforge;

constexpr const char* kUsage = R"(Usage: tensorforge-load [options]

Sends random prompts to a running tensorforge-serve and prints one CSV line per arrival rate.

  --address A          IPv4 address. Default 127.0.0.1
  --port N             Default 8080
  --rates A,B,...      Mean requests per second, as Poisson arrivals. Default 1
  --requests N         Requests per rate. Default 50
  --prompt-tokens N    Median of log-normal prompt lengths. Default 128
  --prompt-sigma S     Standard deviation of their logarithm. Default 0.5. 0 makes all equal
  --output-tokens N    Median of the output lengths. Default 32
  --output-sigma S     Default 0.5
  --max-tokens N       Longest prompt and longest output. Default 1024
  --shared-tokens N    Tokens at the start of each prompt that all requests share. Default 0
  --last-token-id N    Largest token id in prompts. Default 511
  --ttft-target S      Seconds to the first token. Default 1
  --itl-target S       Mean seconds per later token. Default 0.05
  --seed N             Default 0
)";

double number(std::string_view option, const std::string& text, double low, double high) {
  std::istringstream stream(text);
  double value = 0;
  stream >> value;
  check(!stream.fail() && stream.eof() && value >= low && value <= high,
        std::string(option) + ": invalid value " + text);
  return value;
}

std::int64_t integer(std::string_view option, const std::string& text, std::int64_t low,
                     std::int64_t high) {
  std::int64_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  check(error == std::errc() && end == text.data() + text.size() && value >= low && value <= high,
        std::string(option) + ": invalid value " + text);
  return value;
}

int run(int argc, char** argv) {
  constexpr std::int64_t kLargest = 1'000'000;
  std::vector<double> rates = {1};
  sched::WorkloadOptions workload{.requests = 50,
                                  .prompt_median = 128,
                                  .prompt_sigma = 0.5,
                                  .output_median = 32,
                                  .output_sigma = 0.5,
                                  .max_tokens = 1024};
  server::LoadOptions load;
  for (int i = 1; i < argc; ++i) {
    const std::string_view option = argv[i];
    if (option == "--help" || option == "-h") {
      std::cout << kUsage;
      return 0;
    }
    check(i + 1 < argc, "unknown option or missing value: " + std::string(option));
    const std::string value = argv[++i];
    if (option == "--address") {
      load.address = value;
    } else if (option == "--port") {
      load.port = static_cast<std::uint16_t>(integer(option, value, 1, 65535));
    } else if (option == "--rates") {
      rates.clear();
      std::istringstream list(value);
      for (std::string rate; std::getline(list, rate, ',');) {
        rates.push_back(number(option, rate, 1e-3, 1e6));
      }
    } else if (option == "--requests") {
      workload.requests = integer(option, value, 1, 10'000);
    } else if (option == "--prompt-tokens") {
      workload.prompt_median = static_cast<double>(integer(option, value, 1, kLargest));
    } else if (option == "--prompt-sigma") {
      workload.prompt_sigma = number(option, value, 0, 10);
    } else if (option == "--output-tokens") {
      workload.output_median = static_cast<double>(integer(option, value, 1, kLargest));
    } else if (option == "--output-sigma") {
      workload.output_sigma = number(option, value, 0, 10);
    } else if (option == "--max-tokens") {
      workload.max_tokens = integer(option, value, 1, kLargest);
    } else if (option == "--shared-tokens") {
      load.shared_tokens = integer(option, value, 0, kLargest);
    } else if (option == "--last-token-id") {
      load.last_token_id =
          static_cast<std::int32_t>(integer(option, value, load.first_token_id, 100 * kLargest));
    } else if (option == "--ttft-target") {
      load.first_token_target = number(option, value, 0, 1e6);
    } else if (option == "--itl-target") {
      load.token_target = number(option, value, 0, 1e6);
    } else if (option == "--seed") {
      workload.seed = static_cast<std::uint64_t>(integer(option, value, 0, kLargest));
    } else {
      throw Error("unknown option " + std::string(option));
    }
  }

  std::printf(
      "rate,completed,rejected,failed,goodput,output_tokens_per_s,ttft_p50_s,ttft_p95_s,"
      "ttft_p99_s,token_p50_ms,token_p95_ms,token_p99_ms\n");
  std::int64_t completed = 0;
  for (std::size_t i = 0; i < rates.size(); ++i) {
    workload.rate = rates[i];
    // Other prompts for each rate, or the prefix cache would know them from the last one.
    load.seed = workload.seed * rates.size() + i;
    const server::LoadResult r = server::run_load(sched::make_workload(workload), load);
    std::printf("%g,%lld,%lld,%lld,%.3f,%.1f,%.3f,%.3f,%.3f,%.1f,%.1f,%.1f\n", rates[i],
                static_cast<long long>(r.completed), static_cast<long long>(r.rejected),
                static_cast<long long>(r.failed), r.goodput, r.output_tokens_per_second,
                r.first_token.p50, r.first_token.p95, r.first_token.p99, 1e3 * r.time_per_token.p50,
                1e3 * r.time_per_token.p95, 1e3 * r.time_per_token.p99);
    std::fflush(stdout);
    completed += r.completed;
  }
  check(completed > 0, "no request was completed. Is the server running?");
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
