#include "tensorforge/sampler.h"

#include <algorithm>
#include <cmath>

#include "tensorforge/cpu/kernels.h"
#include "tensorforge/error.h"

namespace tensorforge {

Sampler::Sampler(const SamplingParams& params) : params_(params), engine_(params.seed) {
  check(std::isfinite(params.temperature) && params.temperature >= 0.0f,
        "sampling: temperature must be zero or more");
  check(params.top_k >= 0, "sampling: top_k must be zero or more");
  check(params.top_p > 0.0f && params.top_p <= 1.0f, "sampling: top_p must be in (0, 1]");
}

double Sampler::next_uniform() {
  // The standard fixes the output of mt19937_64 but not of uniform_real_distribution, so this
  // keeps a seed reproducible between Linux and macOS.
  return static_cast<double>(engine_() >> 11) * 0x1p-53;
}

std::int32_t Sampler::sample(std::span<const float> logits) {
  check(!logits.empty(), "sampling: no logits");
  for (float logit : logits) check(!std::isnan(logit), "sampling: logits contain NaN");
  if (params_.temperature == 0.0f) {
    return static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                     logits.begin());
  }

  candidates_.clear();
  for (std::size_t i = 0; i < logits.size(); ++i) {
    candidates_.push_back({logits[i], static_cast<std::int32_t>(i)});
  }
  const auto more_likely = [](const Candidate& a, const Candidate& b) {
    return a.logit != b.logit ? a.logit > b.logit : a.token < b.token;
  };
  if (params_.top_k > 0 && static_cast<std::size_t>(params_.top_k) < candidates_.size()) {
    std::nth_element(candidates_.begin(), candidates_.begin() + params_.top_k, candidates_.end(),
                     more_likely);
    candidates_.resize(static_cast<std::size_t>(params_.top_k));
  }
  // Also needed after top_k alone: nth_element leaves an order that differs between libraries.
  std::sort(candidates_.begin(), candidates_.end(), more_likely);

  // Shifting by the maximum before dividing keeps a tiny temperature from producing inf - inf.
  const float maximum = candidates_.front().logit;
  check(std::isfinite(maximum), "sampling: largest logit is not finite");
  probabilities_.clear();
  for (const Candidate& candidate : candidates_) {
    probabilities_.push_back((candidate.logit - maximum) / params_.temperature);
  }
  cpu::softmax(probabilities_);

  std::size_t kept = 0;
  double mass = 0.0;
  while (kept < probabilities_.size()) {
    mass += static_cast<double>(probabilities_[kept++]);
    if (params_.top_p < 1.0f && mass >= static_cast<double>(params_.top_p)) break;
  }

  // Walk the cumulative distribution. Drawing from [0, mass) renormalizes what was kept.
  double remaining = next_uniform() * mass;
  for (std::size_t i = 0; i + 1 < kept; ++i) {
    remaining -= static_cast<double>(probabilities_[i]);
    if (remaining < 0.0) return candidates_[i].token;
  }
  // Rounding can leave a sliver after the last step. Never give it to an impossible token.
  while (kept > 1 && probabilities_[kept - 1] == 0.0f) --kept;
  return candidates_[kept - 1].token;
}

}  // namespace tensorforge
