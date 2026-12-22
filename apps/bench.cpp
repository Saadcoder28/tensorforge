// Measures how throughput grows with the number of concurrent requests. See --help.

#include <charconv>
#include <chrono>
#include <cstdio>
#include <exception>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "tensorforge/engine.h"
#include "tensorforge/make_backend.h"

namespace {

using namespace tensorforge;

constexpr const char* kUsage = R"(Usage: tensorforge-bench --model DIR [options]

  --prompt-tokens N   Random prompt tokens per request. Default 128
  --new-tokens N      Generated tokens per request. Default 64
  --max-concurrency N Doubles from 1 up to this. Default 16
  --token-budget N    Rows per iteration. Default 256
  --device NAME       cpu (default) or cuda
  --threads N         For the cpu device. Default 0 (one per hardware thread)

All requests of a run arrive at once. Prints CSV.
)";

std::int64_t parse(std::string_view option, std::string_view text) {
  std::int64_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  check(error == std::errc() && end == text.data() + text.size() && value >= 0 && value <= 1 << 20,
        std::string(option) + ": invalid value " + std::string(text));
  return value;
}

int run(int argc, char** argv) {
  std::string directory;
  std::int64_t prompt_tokens = 128;
  std::int64_t new_tokens = 64;
  std::int64_t max_concurrency = 16;
  std::int64_t token_budget = 256;
  std::string device = "cpu";
  std::int64_t threads = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string_view option = argv[i];
    if (option == "--help" || option == "-h") {
      std::cout << kUsage;
      return 0;
    }
    check(i + 1 < argc, "unknown option or missing value: " + std::string(option));
    const std::string value = argv[++i];
    if (option == "--model") {
      directory = value;
    } else if (option == "--prompt-tokens") {
      prompt_tokens = parse(option, value);
    } else if (option == "--new-tokens") {
      new_tokens = parse(option, value);
    } else if (option == "--max-concurrency") {
      max_concurrency = parse(option, value);
    } else if (option == "--token-budget") {
      token_budget = parse(option, value);
    } else if (option == "--device") {
      device = value;
    } else if (option == "--threads") {
      threads = parse(option, value);
    } else {
      throw Error("unknown option " + std::string(option));
    }
  }
  check(!directory.empty(), "--model is required");

  const auto backend = make_backend(device, static_cast<int>(threads));
  const LlamaModel model = LlamaModel::load(directory, *backend);
  // A fixed token budget never consults the predictions, so their values do not matter here.
  const sched::LatencyTable latency({std::string(backend->variants(Op::kLinear).front())}, {1, 2},
                                    {0, 1}, [](std::size_t, const sched::Load&) { return 1.0; });

  std::printf(
      "concurrency,seconds,output_tokens_per_second,mean_ttft_ms,mean_decode_interval_ms\n");
  for (std::int64_t concurrency = 1; concurrency <= max_concurrency; concurrency *= 2) {
    constexpr std::int64_t kBlockTokens = 32;
    EngineOptions options;
    options.block_tokens = kBlockTokens;
    options.cache_blocks = concurrency * ((prompt_tokens + new_tokens) / kBlockTokens + 1);
    options.max_running = concurrency;
    options.max_queued = concurrency;
    options.policy.token_budget = token_budget;
    Engine engine(model, latency, options);

    std::mt19937 random(static_cast<unsigned>(concurrency));
    double first_token = 0;
    double interval = 0;
    std::int64_t output_tokens = 0;
    const auto start = std::chrono::steady_clock::now();
    for (std::int64_t i = 0; i < concurrency; ++i) {
      EngineRequest request;
      for (std::int64_t t = 0; t < prompt_tokens; ++t) {
        const auto vocabulary = static_cast<std::uint32_t>(model.config().vocab_size);
        request.prompt.push_back(static_cast<std::int32_t>(random() % vocabulary));
      }
      request.options.max_new_tokens = new_tokens;
      request.options.ignore_eos = true;
      request.on_finish = [&](const GenerationResult& result) {
        first_token += result.time_to_first_token.count();
        if (result.decode_steps > 0) {
          interval += result.decode_time.count() / static_cast<double>(result.decode_steps);
        }
        output_tokens += static_cast<std::int64_t>(result.tokens.size());
      };
      engine.submit(std::move(request));
    }
    engine.run_until_idle();
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto count = static_cast<double>(concurrency);
    std::printf("%lld,%.3f,%.1f,%.1f,%.2f\n", static_cast<long long>(concurrency), seconds,
                static_cast<double>(output_tokens) / seconds, 1e3 * first_token / count,
                1e3 * interval / count);
    std::fflush(stdout);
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
