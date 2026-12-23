#include "tensorforge/drafter.h"

#include <algorithm>

#include "tensorforge/error.h"

namespace tensorforge {
namespace {

constexpr std::int64_t kBlockTokens = 32;

}  // namespace

LookupDrafter::LookupDrafter(std::int64_t longest, std::int64_t shortest)
    : longest_(longest), shortest_(shortest) {
  check(shortest >= 1 && longest >= shortest, "LookupDrafter: invalid match lengths");
}

std::vector<std::int32_t> LookupDrafter::draft(std::span<const std::int32_t> text,
                                               std::int64_t limit) {
  for (std::int64_t length = std::min<std::int64_t>(longest_, std::ssize(text) - 1);
       length >= shortest_; --length) {
    const auto pattern = text.last(static_cast<std::size_t>(length));
    // The text without its last token, so that the pattern cannot find itself.
    const auto earlier = text.first(text.size() - 1);
    const auto match =
        std::find_end(earlier.begin(), earlier.end(), pattern.begin(), pattern.end());
    if (match == earlier.end()) continue;
    const auto next = text.begin() + (match - earlier.begin()) + length;
    return {next, next + std::min<std::int64_t>(limit, text.end() - next)};
  }
  return {};
}

ModelDrafter::ModelDrafter(const LlamaModel& model, std::int64_t max_tokens)
    : model_(&model),
      max_tokens_(std::min(max_tokens, model.config().max_positions)),
      pool_(model.backend(), model.config(), (max_tokens_ + kBlockTokens - 1) / kBlockTokens,
            kBlockTokens) {}

std::int32_t ModelDrafter::most_likely_next(std::span<const std::int32_t> tokens) {
  const Tensor logits = model_->forward(tokens, cache_);
  cached_.insert(cached_.end(), tokens.begin(), tokens.end());
  const Tensor host = make_host_tensor(DType::kF32, logits.shape());
  model_->backend().copy_to_host(logits, host);
  const auto values = host.host<const float>();
  return static_cast<std::int32_t>(std::max_element(values.begin(), values.end()) - values.begin());
}

std::vector<std::int32_t> ModelDrafter::draft(std::span<const std::int32_t> text,
                                              std::int64_t limit) {
  // The last guess needs no cache position, because it is never fed back.
  limit = std::min(limit, max_tokens_ - std::ssize(text) + 1);
  if (limit <= 0) return {};
  // Keep what the cache has in common with the text. At least one token must run to get logits.
  const auto known = text.first(text.size() - 1);
  const auto [end, unused] =
      std::mismatch(known.begin(), known.end(), cached_.begin(), cached_.end());
  const auto common = static_cast<std::size_t>(end - known.begin());
  cache_.truncate(static_cast<std::int64_t>(common));
  cached_.resize(common);

  std::vector<std::int32_t> guesses = {most_likely_next(text.subspan(common))};
  while (std::ssize(guesses) < limit) {
    const std::int32_t last = guesses.back();
    guesses.push_back(most_likely_next({&last, 1}));
  }
  return guesses;
}

}  // namespace tensorforge
