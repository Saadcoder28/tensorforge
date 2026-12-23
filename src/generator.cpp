#include "tensorforge/generator.h"

#include <algorithm>

namespace tensorforge {
namespace {

Tensor to_host(const LlamaModel& model, const Tensor& logits) {
  if (logits.device() == DeviceType::kCpu) return logits;
  const Tensor host = make_host_tensor(DType::kF32, logits.shape());
  model.backend().copy_to_host(logits, host);
  return host;
}

}  // namespace

const char* finish_reason_name(FinishReason reason) {
  switch (reason) {
    case FinishReason::kStopToken:
      return "stop_token";
    case FinishReason::kMaxNewTokens:
      return "max_new_tokens";
    case FinishReason::kContextFull:
      return "context_full";
    case FinishReason::kCancelled:
      return "cancelled";
  }
  return "unknown";
}

bool is_stop_token(const ModelConfig& config, const GenerationOptions& options,
                   std::int32_t token) {
  const auto contains = [token](const std::vector<std::int32_t>& tokens) {
    return std::find(tokens.begin(), tokens.end(), token) != tokens.end();
  };
  return contains(options.stop_tokens) || (!options.ignore_eos && contains(config.eos_tokens));
}

std::int64_t max_cache_positions(const ModelConfig& config, const GenerationOptions& options,
                                 std::int64_t prompt_tokens) {
  const std::int64_t room = config.max_positions - prompt_tokens;
  return prompt_tokens + std::min(options.max_new_tokens - 1, room);
}

void check_request(const ModelConfig& config, const GenerationOptions& options,
                   std::span<const std::int32_t> prompt) {
  check(!prompt.empty(), "generate: the prompt is empty");
  check(static_cast<std::int64_t>(prompt.size()) <= config.max_positions,
        "generate: the prompt exceeds the model's context");
  for (std::int32_t token : prompt) {
    check(token >= 0 && token < config.vocab_size, "generate: token id out of range");
  }
  check(options.max_new_tokens > 0, "generate: max_new_tokens must be positive");
  check(options.prefill_chunk >= 0, "generate: prefill_chunk must be zero or more");
  check(options.max_draft >= 0, "generate: max_draft must be zero or more");
}

GenerationResult generate(const LlamaModel& model, std::span<const std::int32_t> prompt,
                          const GenerationOptions& options, const TokenCallback& on_token,
                          Drafter* drafter) {
  const ModelConfig& config = model.config();
  check_request(config, options, prompt);
  const auto prompt_size = static_cast<std::int64_t>(prompt.size());

  using Clock = std::chrono::steady_clock;
  const Clock::time_point start = Clock::now();
  const std::int64_t positions = max_cache_positions(config, options, prompt_size);
  KvBlockPool pool(model.backend(), config, /*blocks=*/1, /*block_tokens=*/positions);
  SequenceCache cache(pool);
  Sampler sampler(options.sampling);

  const std::int64_t chunk = options.prefill_chunk > 0 ? options.prefill_chunk : prompt_size;
  Tensor logits;
  for (std::int64_t begin = 0; begin < prompt_size; begin += chunk) {
    const std::int64_t count = std::min(chunk, prompt_size - begin);
    logits = model.forward(
        prompt.subspan(static_cast<std::size_t>(begin), static_cast<std::size_t>(count)), cache);
  }
  std::int32_t token = sampler.sample(to_host(model, logits).host<const float>());
  const Clock::time_point first = Clock::now();

  GenerationResult result;
  result.time_to_first_token = first - start;
  // Takes the next token of the text. Returns false if it ends the request.
  const auto accept = [&](std::int32_t next) {
    if (is_stop_token(config, options, next)) {
      result.finish_reason = FinishReason::kStopToken;
      return false;
    }
    result.tokens.push_back(next);
    const std::int64_t length = prompt_size + std::ssize(result.tokens);
    if (on_token && !on_token(next)) {
      result.finish_reason = FinishReason::kCancelled;
    } else if (std::ssize(result.tokens) == options.max_new_tokens) {
      result.finish_reason = FinishReason::kMaxNewTokens;
    } else if (length > config.max_positions) {
      result.finish_reason = FinishReason::kContextFull;
    } else {
      return true;
    }
    return false;
  };

  std::vector<std::int32_t> text(prompt.begin(), prompt.end());  // Only kept for the drafter.
  std::int64_t draft_length = std::min<std::int64_t>(2, options.max_draft);
  bool running = accept(token);
  while (running) {
    std::vector<std::int32_t> input = {token};
    if (drafter != nullptr) {
      text.insert(text.end(), result.tokens.begin() + (std::ssize(text) - prompt_size),
                  result.tokens.end());
      // Each step yields one token more than were guessed correctly, and none may be too many. All
      // but the last token of the request need a cache position, so this also keeps to the cache.
      const std::int64_t limit = std::min(draft_length, positions - cache.length() - 1);
      if (limit > 0) {
        for (std::int32_t guess : drafter->draft(text, limit)) {
          if (guess < 0 || guess >= config.vocab_size) break;
          input.push_back(guess);
        }
      }
    }
    const std::int64_t past = cache.length();
    const Tensor rows = to_host(model, model.forward(input, cache, Logits::kEveryPosition));
    ++result.decode_steps;

    const auto guesses = static_cast<std::int64_t>(input.size()) - 1;
    std::int64_t accepted = 0;
    for (bool guessed = true; running && guessed;) {
      token = sampler.sample(rows.slice(accepted, 1).host<const float>());
      guessed = accepted < guesses && token == input[static_cast<std::size_t>(accepted) + 1];
      if (guessed) ++accepted;
      ++result.decoded_tokens;
      running = accept(token);
    }
    result.drafted_tokens += guesses;
    result.accepted_tokens += accepted;
    if (accepted < guesses) cache.truncate(past + 1 + accepted);
    // Longer drafts after success, shorter ones after a wrong guess.
    if (guesses > 0) {
      draft_length = accepted == guesses ? std::min(options.max_draft, 2 * draft_length)
                                         : std::min(options.max_draft, accepted + 1);
    }
  }
  result.decode_time = Clock::now() - first;
  return result;
}

}  // namespace tensorforge
