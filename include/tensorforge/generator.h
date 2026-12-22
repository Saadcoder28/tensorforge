#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "tensorforge/drafter.h"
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
  // Most tokens to guess per step, if generate() gets a drafter.
  std::int64_t max_draft = 8;
};

enum class FinishReason : std::uint8_t { kStopToken, kMaxNewTokens, kContextFull, kCancelled };
const char* finish_reason_name(FinishReason reason);

struct GenerationResult {
  std::vector<std::int32_t> tokens;  // Without the stop token.
  FinishReason finish_reason = FinishReason::kMaxNewTokens;
  std::chrono::duration<double> time_to_first_token{};
  std::chrono::duration<double> decode_time{};  // From the first token to the end.
  std::int64_t decode_steps = 0;                // Forward passes inside decode_time.
  std::int64_t decoded_tokens = 0;              // Tokens sampled inside decode_time.
  std::int64_t cached_prompt_tokens = 0;        // Prompt tokens that did not need to run.
  std::int64_t drafted_tokens = 0;              // Guesses that ran.
  std::int64_t accepted_tokens = 0;             // Guesses that the model agreed with.
};

// Called with each token as soon as it is known. Return false to cancel.
using TokenCallback = std::function<bool(std::int32_t)>;

// Whether `token` ends a request with these options.
bool is_stop_token(const ModelConfig& config, const GenerationOptions& options, std::int32_t token);

// Cache positions that a request can use. The last generated token is returned but never fed back,
// so it needs none.
std::int64_t max_cache_positions(const ModelConfig& config, const GenerationOptions& options,
                                 std::int64_t prompt_tokens);

// Throws if the prompt or the options cannot be run by a model with this config.
void check_request(const ModelConfig& config, const GenerationOptions& options,
                   std::span<const std::int32_t> prompt);

// Autoregressive generation for one sequence.
//
// With a drafter, a step runs the newest token together with guesses for the ones after it. The
// sampler then draws the token after each of them in order, exactly as it would without guesses,
// and the step ends at the first one that was guessed wrong. The output is therefore the same with
// any drafter and any seed, as long as the logits do not depend on how many rows run together. That
// holds for the CPU backend. On a GPU, rounding can differ between kernels and flip a near tie.
GenerationResult generate(const LlamaModel& model, std::span<const std::int32_t> prompt,
                          const GenerationOptions& options, const TokenCallback& on_token = {},
                          Drafter* drafter = nullptr);

}  // namespace tensorforge
