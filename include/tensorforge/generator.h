#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "tensorforge/llama.h"
#include "tensorforge/sampler.h"

namespace tensorforge {

struct GenerationOptions {
  std::int64_t max_new_tokens = 128;
  SamplingParams sampling = {};
  std::vector<std::int32_t> stop_tokens = {};  // In addition to the model's end-of-sequence tokens.
  bool ignore_eos = false;                     // For benchmarks that need a fixed output length.
  // Largest number of prompt tokens per forward pass. Zero runs the prompt in one pass.
  std::int64_t prefill_chunk = 0;
};

enum class FinishReason : std::uint8_t { kStopToken, kMaxNewTokens, kContextFull, kCancelled };
const char* finish_reason_name(FinishReason reason);

struct GenerationResult {
  std::vector<std::int32_t> tokens;  // Without the stop token.
  FinishReason finish_reason = FinishReason::kMaxNewTokens;
  std::chrono::duration<double> time_to_first_token{};
  std::chrono::duration<double> decode_time{};  // From the first token to the end.
  std::int64_t decode_steps = 0;                // Forward passes inside decode_time.
};

// Called with each token as soon as it is known. Return false to cancel.
using TokenCallback = std::function<bool(std::int32_t)>;

// Autoregressive generation for one sequence.
GenerationResult generate(const LlamaModel& model, std::span<const std::int32_t> prompt,
                          const GenerationOptions& options, const TokenCallback& on_token = {});

}  // namespace tensorforge
