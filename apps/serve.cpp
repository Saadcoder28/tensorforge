// HTTP server with an OpenAI-compatible API. See --help.

#include <charconv>
#include <csignal>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>

#include "tensorforge/make_backend.h"
#include "tensorforge/server/server.h"

namespace {

using namespace tensorforge;

constexpr const char* kUsage = R"(Usage: tensorforge-serve --model DIR [options]

  --address A         IPv4 address to listen on. Default 127.0.0.1, this machine only
  --port N            Default 8080
  --name NAME         Model name in responses. Default: the name of DIR
  --cache-tokens N    Size of the KV cache in tokens, shared by all requests. Default 16384
  --max-running N     Requests in a batch. Default 32
  --max-queued N      Waiting requests, after which new ones get status 503. Default 256
  --token-budget N    Rows per iteration. Default 256
  --no-prefix-cache   Do not reuse the work of earlier prompts
  --weights FORMAT    compact (default) keeps BF16 matrices as they are, f32 widens them,
                      int8 and int4 quantize them while loading
  --device NAME       cpu (default) or cuda
  --threads N         For the cpu device. Default 0 (one per hardware thread)

There is no authentication and no encryption. Put a proxy in front before listening on a network.
)";

std::int64_t parse(std::string_view option, std::string_view text, std::int64_t largest) {
  std::int64_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  check(error == std::errc() && end == text.data() + text.size() && value >= 0 && value <= largest,
        std::string(option) + ": invalid value " + std::string(text));
  return value;
}

int run(int argc, char** argv) {
  constexpr std::int64_t kLargest = 1 << 30;
  std::string directory;
  std::string device = "cpu";
  WeightFormat weights = WeightFormat::kCompact;
  std::int64_t threads = 0;
  std::int64_t cache_tokens = 16384;
  server::ServerOptions options;
  options.model_name.clear();
  for (int i = 1; i < argc; ++i) {
    const std::string_view option = argv[i];
    if (option == "--help" || option == "-h") {
      std::cout << kUsage;
      return 0;
    }
    if (option == "--no-prefix-cache") {
      options.engine.prefix_cache = false;
      continue;
    }
    check(i + 1 < argc, "unknown option or missing value: " + std::string(option));
    const std::string value = argv[++i];
    if (option == "--model") {
      directory = value;
    } else if (option == "--address") {
      options.address = value;
    } else if (option == "--port") {
      options.port = static_cast<std::uint16_t>(parse(option, value, 65535));
    } else if (option == "--name") {
      options.model_name = value;
    } else if (option == "--cache-tokens") {
      cache_tokens = parse(option, value, kLargest);
    } else if (option == "--max-running") {
      options.engine.max_running = parse(option, value, kLargest);
    } else if (option == "--max-queued") {
      options.engine.max_queued = parse(option, value, kLargest);
    } else if (option == "--token-budget") {
      options.engine.policy.token_budget = parse(option, value, kLargest);
    } else if (option == "--device") {
      device = value;
    } else if (option == "--weights") {
      weights = parse_weight_format(value);
    } else if (option == "--threads") {
      threads = parse(option, value, 1024);
    } else {
      throw Error("unknown option " + std::string(option));
    }
  }
  check(!directory.empty(), "--model is required");

  // Blocked before any thread starts, so that all of them inherit it and only sigwait() below sees
  // the signals.
  sigset_t signals;
  sigemptyset(&signals);
  sigaddset(&signals, SIGINT);
  sigaddset(&signals, SIGTERM);
  pthread_sigmask(SIG_BLOCK, &signals, nullptr);

  const std::filesystem::path path = std::filesystem::absolute(directory).lexically_normal();
  if (options.model_name.empty()) {
    options.model_name =
        (path.has_filename() ? path.filename() : path.parent_path().filename()).string();
  }
  options.engine.cache_blocks = cache_tokens / options.engine.block_tokens;
  const auto backend = make_backend(device, static_cast<int>(threads));
  const Tokenizer tokenizer(path / "tokenizer.json");
  const LlamaModel model = LlamaModel::load(path, *backend, weights);
  // A fixed token budget never consults the predictions, so their values do not matter here.
  const sched::LatencyTable latency({std::string(backend->variants(Op::kLinear).front())}, {1, 2},
                                    {0, 1}, [](std::size_t, const sched::Load&) { return 1.0; });
  const server::Server server(model, tokenizer, latency, options);
  std::fprintf(stderr, "serving %s on http://%s:%d\n", options.model_name.c_str(),
               options.address.c_str(), server.port());
  int signal = 0;
  sigwait(&signals, &signal);
  std::fprintf(stderr, "stopping\n");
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
