#include "tensorforge/evaluate.h"

#include <algorithm>
#include <cmath>

#include "tensorforge/error.h"
#include "tensorforge/kv_cache.h"

namespace tensorforge {
namespace {

// log(softmax(logits)[token])
double log_probability(std::span<const float> logits, std::int32_t token) {
  const double largest = *std::max_element(logits.begin(), logits.end());
  double total = 0;
  for (float value : logits) total += std::exp(static_cast<double>(value) - largest);
  return static_cast<double>(logits[static_cast<std::size_t>(token)]) - largest - std::log(total);
}

}  // namespace

double TextLoss::perplexity() const { return std::exp(mean_nll); }

TextLoss text_loss(const LlamaModel& model, std::span<const std::int32_t> tokens,
                   std::int64_t window) {
  check(window >= 2, "text_loss: a window needs at least two tokens");
  check(std::ssize(tokens) >= window, "text_loss: the text is shorter than one window");
  constexpr std::int64_t kBlockTokens = 32;
  Backend& backend = model.backend();
  KvBlockPool pool(backend, model.config(), (window + kBlockTokens - 1) / kBlockTokens,
                   kBlockTokens);
  const auto vocabulary = static_cast<std::size_t>(model.config().vocab_size);
  const Tensor host = make_host_tensor(DType::kF32, {window, model.config().vocab_size});
  double total = 0;
  TextLoss loss;
  for (std::int64_t start = 0; start + window <= std::ssize(tokens); start += window) {
    const auto text =
        tokens.subspan(static_cast<std::size_t>(start), static_cast<std::size_t>(window));
    SequenceCache cache(pool);
    backend.copy_to_host(model.forward(text, cache, Logits::kEveryPosition), host);
    const std::span<const float> logits = host.host<const float>();
    for (std::size_t i = 0; i + 1 < text.size(); ++i) {
      total -= log_probability(logits.subspan(i * vocabulary, vocabulary), text[i + 1]);
    }
    loss.tokens += window - 1;
  }
  loss.mean_nll = total / static_cast<double>(loss.tokens);
  return loss;
}

}  // namespace tensorforge
