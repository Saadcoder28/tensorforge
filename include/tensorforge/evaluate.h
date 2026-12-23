#pragma once

#include <cstdint>
#include <span>

#include "tensorforge/llama.h"

namespace tensorforge {

struct TextLoss {
  double mean_nll = 0;  // Mean negative log-likelihood per scored token, in nats.
  std::int64_t tokens = 0;

  double perplexity() const;
};

// How well the model predicts a text. The tokens are split into windows that do not overlap, each
// starts with an empty cache, and every token but the first of a window is scored. An incomplete
// last window is left out. Comparing two weight formats on the same text shows what one costs.
TextLoss text_loss(const LlamaModel& model, std::span<const std::int32_t> tokens,
                   std::int64_t window);

}  // namespace tensorforge
