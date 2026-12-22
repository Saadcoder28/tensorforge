// Measures the matrix kernels of a backend on the shapes of a model. See --help.

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <exception>
#include <iostream>
#include <string>
#include <string_view>

#include "tensorforge/make_backend.h"
#include "tensorforge/sched/linear_profile.h"

namespace {

using namespace tensorforge;

constexpr const char* kUsage = R"(Usage: tensorforge-profile --model DIR [options]

  --model DIR      Directory with a config.json. No weights are needed
  --device NAME    cpu (default) or cuda
  --kernels A,B    Default: every variant of the device
  --max-rows N     Largest batch. Default 2048
  --rounds N       Samples per point. Default 15
  --threads N      For the cpu device. Default 0 (one per hardware thread)

Prints CSV that tensorforge-simulate --profile-file reads, and a summary to stderr.
)";

int parse(std::string_view option, std::string_view text) {
  int value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  check(error == std::errc() && end == text.data() + text.size() && value >= 0 && value <= 1 << 20,
        std::string(option) + ": invalid value " + std::string(text));
  return value;
}

int run(int argc, char** argv) {
  std::string directory;
  std::string device = "cpu";
  int max_rows = 2048;
  int threads = 0;
  sched::MeasureOptions options;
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
    } else if (option == "--device") {
      device = value;
    } else if (option == "--kernels") {
      for (std::size_t begin = 0; begin <= value.size();) {
        const std::size_t end = std::min(value.find(',', begin), value.size());
        options.kernels.push_back(value.substr(begin, end - begin));
        begin = end + 1;
      }
    } else if (option == "--max-rows") {
      max_rows = parse(option, value);
    } else if (option == "--rounds") {
      options.rounds = parse(option, value);
    } else if (option == "--threads") {
      threads = parse(option, value);
    } else {
      throw Error("unknown option " + std::string(option));
    }
  }
  check(!directory.empty(), "--model is required");

  const ModelConfig config = ModelConfig::from_file(directory + "/config.json");
  const auto backend = make_backend(device, threads);
  const auto shapes = sched::linear_shapes(config);
  const auto rows = sched::profile_rows(max_rows);
  options.on_round = [&](int round) {
    std::fprintf(stderr, "\rround %d of %d", round, options.rounds);
  };
  const auto timings = sched::measure_linear(*backend, shapes, rows, options);
  std::fprintf(stderr, "\n");
  std::printf("# device %s, %d rounds\n%s", device.c_str(), options.rounds,
              sched::to_csv(timings).c_str());

  const sched::LatencyTable table = sched::linear_latency_table(timings);
  std::fprintf(stderr, "matrix products of one forward pass, in ms\n%6s", "rows");
  for (const std::string& kernel : table.kernels()) std::fprintf(stderr, " %10s", kernel.c_str());
  std::fprintf(stderr, "  fastest\n");
  for (std::int64_t count : rows) {
    const sched::Load load{count, 0};
    std::fprintf(stderr, "%6lld", static_cast<long long>(count));
    for (std::size_t k = 0; k < table.kernels().size(); ++k) {
      std::fprintf(stderr, " %10.3f", 1e3 * table.seconds(k, load));
    }
    std::fprintf(stderr, "  %s\n", table.kernels()[table.fastest_kernel(load)].c_str());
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
