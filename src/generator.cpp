#include "tensorforge/generator.h"

#include <algorithm>

namespace tensorforge {
namespace {

std::int32_t sample_last_row(const LlamaModel& model, const Tensor& logits, Sampler& sampler) {
  if (logits.device() == DeviceType::kCpu) return sampler.sample(logits.host<const float>());
  const Tensor host = make_host_tensor(DType::kF32, logits.shape());
  model.backend().copy_to_host(logits, host);
  return sampler.sample(host.host<const float>());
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
}

GenerationResult generate(const LlamaModel& model, std::span<const std::int32_t> prompt,
                          const GenerationOptions& options, const TokenCallback& on_token) {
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
  std::int32_t token = sample_last_row(model, logits, sampler);
  const Clock::time_point first = Clock::now();

  GenerationResult result;
  result.time_to_first_token = first - start;
  while (true) {
    if (is_stop_token(config, options, token)) {
      result.finish_reason = FinishReason::kStopToken;
      break;
    }
    result.tokens.push_back(token);
    if (on_token && !on_token(token)) {
      result.finish_reason = FinishReason::kCancelled;
      break;
    }
    if (static_cast<std::int64_t>(result.tokens.size()) == options.max_new_tokens) {
      result.finish_reason = FinishReason::kMaxNewTokens;
      break;
    }
    if (cache.length() == config.max_positions) {
      result.finish_reason = FinishReason::kContextFull;
      break;
    }
    logits = model.forward({&token, 1}, cache);
    token = sample_last_row(model, logits, sampler);
    ++result.decode_steps;
  }
  result.decode_time = Clock::now() - first;
  return result;
}

}  // namespace tensorforge
