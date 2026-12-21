#pragma once

#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace tensorforge {

struct SamplingParams {
  float temperature = 0.0f;  // Zero always picks the most likely token.
  std::int32_t top_k = 0;    // Keep the k most likely tokens. Zero keeps all of them.
  float top_p = 1.0f;        // Then keep the smallest set with at least this much probability.
  std::uint64_t seed = 0;
};

// Picks the next token from one row of logits. Each request owns a sampler, so its random stream
// does not depend on which other requests share a batch with it.
class Sampler {
 public:
  explicit Sampler(const SamplingParams& params);

  std::int32_t sample(std::span<const float> logits);

 private:
  struct Candidate {
    float logit;
    std::int32_t token;
  };

  double next_uniform();  // In [0, 1).

  SamplingParams params_;
  std::mt19937_64 engine_;
  std::vector<Candidate> candidates_;
  std::vector<float> probabilities_;
};

}  // namespace tensorforge
