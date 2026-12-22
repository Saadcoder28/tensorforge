// Command-line text generation: tensorforge-generate --model DIR --prompt TEXT

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "tensorforge/chat.h"
#include "tensorforge/drafter.h"
#include "tensorforge/generator.h"
#include "tensorforge/llama.h"
#include "tensorforge/make_backend.h"
#include "tensorforge/tokenizer.h"

namespace {

using namespace tensorforge;

constexpr const char* kUsage = R"(Usage: tensorforge-generate --model DIR --prompt TEXT [options]

  --chat                Wrap the prompt in the ChatML format that SmolLM2-Instruct was trained on
  --system TEXT         System message for --chat
  --max-new-tokens N    Default 128
  --temperature T       Default 0, which always picks the most likely token
  --top-k K             Default 0 (off)
  --top-p P             Default 1 (off)
  --seed S              Default 0
  --speculate MODE      off (default), or lookup: guess tokens from repetitions in the text and
                        check several at once. The output stays the same
  --draft-model DIR     Let a smaller model with the same vocabulary guess instead
  --max-draft N         Most guesses per step. Default 8
  --prefill-chunk N     Prompt tokens per forward pass. Default 0 (all at once)
  --device NAME         cpu (default) or cuda
  --threads N           For the cpu device. Default 0 (one per hardware thread)
  --weights FORMAT      compact (default) keeps BF16 matrices as they are, f32 widens them,
                        int8 and int4 quantize them while loading
  --ignore-eos          Keep going after an end-of-sequence token
  --profile             Print the time spent in each operation
)";

struct Arguments {
  std::string model;
  std::optional<std::string> prompt;
  std::optional<std::string> system;
  bool chat = false;
  bool profile = false;
  bool help = false;
  std::string device = "cpu";
  WeightFormat weights = WeightFormat::kCompact;
  bool lookup = false;
  std::string draft_model;
  int threads = 0;
  GenerationOptions generation;
};

template <typename T>
T parse_integer(std::string_view option, std::string_view text) {
  T value{};
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  check(error == std::errc() && end == text.data() + text.size(),
        std::string(option) + ": not a valid integer: " + std::string(text));
  return value;
}

float parse_float(std::string_view option, const std::string& text) {
  std::size_t used = 0;
  try {
    const float value = std::stof(text, &used);
    if (used == text.size()) return value;
  } catch (const std::exception&) {
  }
  throw Error(std::string(option) + ": not a valid number: " + text);
}

Arguments parse_arguments(int argc, char** argv) {
  Arguments arguments;
  for (int i = 1; i < argc; ++i) {
    const std::string_view option = argv[i];
    const auto value = [&]() -> std::string {
      check(i + 1 < argc, std::string(option) + " needs a value");
      return argv[++i];
    };
    SamplingParams& sampling = arguments.generation.sampling;
    if (option == "--model") {
      arguments.model = value();
    } else if (option == "--prompt") {
      arguments.prompt = value();
    } else if (option == "--system") {
      arguments.system = value();
    } else if (option == "--chat") {
      arguments.chat = true;
    } else if (option == "--max-new-tokens") {
      arguments.generation.max_new_tokens = parse_integer<std::int64_t>(option, value());
    } else if (option == "--temperature") {
      sampling.temperature = parse_float(option, value());
    } else if (option == "--top-k") {
      sampling.top_k = parse_integer<std::int32_t>(option, value());
    } else if (option == "--top-p") {
      sampling.top_p = parse_float(option, value());
    } else if (option == "--seed") {
      sampling.seed = parse_integer<std::uint64_t>(option, value());
    } else if (option == "--speculate") {
      const std::string mode(value());
      check(mode == "off" || mode == "lookup", "--speculate must be off or lookup");
      arguments.lookup = mode == "lookup";
    } else if (option == "--draft-model") {
      arguments.draft_model = value();
    } else if (option == "--max-draft") {
      arguments.generation.max_draft = parse_integer<std::int64_t>(option, value());
    } else if (option == "--prefill-chunk") {
      arguments.generation.prefill_chunk = parse_integer<std::int64_t>(option, value());
    } else if (option == "--device") {
      arguments.device = value();
    } else if (option == "--threads") {
      arguments.threads = parse_integer<int>(option, value());
    } else if (option == "--weights") {
      arguments.weights = parse_weight_format(value());
    } else if (option == "--ignore-eos") {
      arguments.generation.ignore_eos = true;
    } else if (option == "--profile") {
      arguments.profile = true;
    } else if (option == "--help" || option == "-h") {
      arguments.help = true;
    } else {
      throw Error("unknown option " + std::string(option));
    }
  }
  if (!arguments.help) {
    check(!arguments.model.empty(), "--model is required");
    check(arguments.prompt.has_value(), "--prompt is required");
  }
  return arguments;
}

std::vector<TokenId> build_prompt(const Tokenizer& tokenizer, Arguments& arguments) {
  if (!arguments.chat) return tokenizer.encode(*arguments.prompt, ControlTokens::kAsText);
  std::vector<ChatMessage> messages;
  if (arguments.system) messages.push_back({"system", *arguments.system});
  messages.push_back({"user", *arguments.prompt});
  ChatPrompt prompt = chatml_prompt(tokenizer, messages);
  arguments.generation.stop_tokens.push_back(prompt.end_of_turn);
  return std::move(prompt.tokens);
}

int run(int argc, char** argv) {
  Arguments arguments = parse_arguments(argc, argv);
  if (arguments.help) {
    std::cout << kUsage;
    return 0;
  }
  const auto owned_backend = make_backend(arguments.device, arguments.threads);
  Backend& backend = *owned_backend;
  const std::filesystem::path directory = arguments.model;
  const Tokenizer tokenizer(directory / "tokenizer.json");
  const LlamaModel model = LlamaModel::load(directory, backend, arguments.weights);
  const std::vector<TokenId> prompt = build_prompt(tokenizer, arguments);

  std::map<Op, double> seconds;
  if (arguments.profile) {
    backend.set_observer([&](const KernelEvent& event) {
      seconds[event.op] += std::chrono::duration<double>(event.duration).count();
    });
  }
  std::optional<LlamaModel> draft_model;
  std::unique_ptr<Drafter> drafter;
  if (!arguments.draft_model.empty()) {
    draft_model.emplace(LlamaModel::load(arguments.draft_model, backend, arguments.weights));
    check(draft_model->config().vocab_size == model.config().vocab_size,
          "--draft-model: the models have different vocabularies");
    drafter = std::make_unique<ModelDrafter>(
        *draft_model, std::ssize(prompt) + arguments.generation.max_new_tokens);
  } else if (arguments.lookup) {
    drafter = std::make_unique<LookupDrafter>();
  }
  StreamDecoder decoder(tokenizer);
  const GenerationResult result = generate(
      model, prompt, arguments.generation,
      [&](std::int32_t token) {
        std::cout << decoder.push(token) << std::flush;
        return true;
      },
      drafter.get());
  std::cout << decoder.finish() << std::endl;

  // Statistics go to stderr, so that stdout holds only the generated text.
  std::fprintf(stderr, "\nprompt %zu tokens, generated %zu tokens, finish %s, device %s\n",
               prompt.size(), result.tokens.size(), finish_reason_name(result.finish_reason),
               arguments.device.c_str());
  std::fprintf(stderr, "time to first token %.1f ms", 1e3 * result.time_to_first_token.count());
  if (result.decoded_tokens > 0) {
    std::fprintf(stderr, ", decode %.1f tokens/s",
                 static_cast<double>(result.decoded_tokens) / result.decode_time.count());
  }
  if (drafter != nullptr) {
    std::fprintf(stderr, ", %lld of %lld guesses right, %.2f tokens per step",
                 static_cast<long long>(result.accepted_tokens),
                 static_cast<long long>(result.drafted_tokens),
                 static_cast<double>(result.decoded_tokens) /
                     static_cast<double>(std::max<std::int64_t>(1, result.decode_steps)));
  }
  std::fprintf(stderr, "\n");
  for (const auto& [op, total] : seconds) {
    std::fprintf(stderr, "  %-10s %8.1f ms\n", op_name(op), 1e3 * total);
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
