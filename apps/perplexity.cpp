// Measures how well a model predicts a text file, to compare weight formats. See --help.

#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "tensorforge/evaluate.h"
#include "tensorforge/make_backend.h"
#include "tensorforge/tokenizer.h"

namespace {

using namespace tensorforge;

constexpr const char* kUsage = R"(Usage: tensorforge-perplexity --model DIR --file TEXT [options]

  --weights A,B    Formats to compare: compact, f32, int8, int4. Default compact,int8,int4
  --window N       Tokens per independent piece of text. Default 512
  --max-tokens N   Use only the start of the file. Default 0 (all)
  --device NAME    cpu (default) or cuda
  --threads N      For the cpu device. Default 0 (one per hardware thread)

Prints CSV. Lower perplexity is better. Only compare numbers with the same file and window.
)";

std::int64_t parse(std::string_view option, std::string_view text) {
  std::int64_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  check(error == std::errc() && end == text.data() + text.size() && value >= 0 && value <= 1 << 30,
        std::string(option) + ": invalid value " + std::string(text));
  return value;
}

int run(int argc, char** argv) {
  std::filesystem::path directory;
  std::string file;
  std::string formats = "compact,int8,int4";
  std::string device = "cpu";
  std::int64_t window = 512;
  std::int64_t max_tokens = 0;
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
    } else if (option == "--file") {
      file = value;
    } else if (option == "--weights") {
      formats = value;
    } else if (option == "--window") {
      window = parse(option, value);
    } else if (option == "--max-tokens") {
      max_tokens = parse(option, value);
    } else if (option == "--device") {
      device = value;
    } else if (option == "--threads") {
      threads = parse(option, value);
    } else {
      throw Error("unknown option " + std::string(option));
    }
  }
  check(!directory.empty() && !file.empty(), "--model and --file are required");

  std::ifstream stream(file, std::ios::binary);
  check(stream.good(), "cannot read " + file);
  const std::string text(std::istreambuf_iterator<char>(stream), {});
  std::vector<TokenId> tokens =
      Tokenizer(directory / "tokenizer.json").encode(text, ControlTokens::kAsText);
  if (max_tokens > 0 && std::ssize(tokens) > max_tokens) {
    tokens.resize(static_cast<std::size_t>(max_tokens));
  }

  const auto backend = make_backend(device, static_cast<int>(threads));
  std::printf("weights,weight_mb,tokens,mean_nll,perplexity,seconds\n");
  for (std::size_t begin = 0; begin <= formats.size();) {
    const std::size_t end = std::min(formats.find(',', begin), formats.size());
    const std::string name = formats.substr(begin, end - begin);
    begin = end + 1;
    const LlamaModel model = LlamaModel::load(directory, *backend, parse_weight_format(name));
    const auto start = std::chrono::steady_clock::now();
    const TextLoss loss = text_loss(model, tokens, window);
    const std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start;
    std::printf("%s,%.1f,%lld,%.5f,%.3f,%.1f\n", name.c_str(),
                1e-6 * static_cast<double>(model.weight_bytes()),
                static_cast<long long>(loss.tokens), loss.mean_nll, loss.perplexity(),
                seconds.count());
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
