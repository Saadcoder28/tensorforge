#include <algorithm>
#include <cmath>
#include <vector>

#include "tensorforge/cpu/kernels.h"
#include "tensorforge/error.h"

namespace tensorforge::cpu {

void softmax(std::span<float> values) {
  check(!values.empty(), "softmax: no values");
  // A NaN fails every comparison and could hide from max_element, but it always reaches the sum.
  const float maximum = *std::max_element(values.begin(), values.end());
  check(std::isfinite(maximum), "softmax: maximum is not finite");
  float total = 0.0f;
  for (float& value : values) {
    value = std::exp(value - maximum);
    total += value;
  }
  check(std::isfinite(total), "softmax: input contains NaN");
  for (float& value : values) value /= total;
}

void rms_norm(const float* x, const float* weight, float* out, std::int64_t rows, std::int64_t dim,
              float eps) {
  for (std::int64_t t = 0; t < rows; ++t) {
    const float* input = x + t * dim;
    float* output = out + t * dim;
    const float mean_square = dot(input, input, dim) / static_cast<float>(dim);
    const float scale = 1.0f / std::sqrt(mean_square + eps);
    for (std::int64_t i = 0; i < dim; ++i) output[i] = input[i] * scale * weight[i];
  }
}

void rope_table(float* cos, float* sin, std::int64_t positions, std::int64_t head_dim,
                double theta) {
  check(head_dim > 0 && head_dim % 2 == 0, "rope_table: head_dim must be even");
  const std::int64_t half = head_dim / 2;
  for (std::int64_t i = 0; i < half; ++i) {
    const double frequency =
        std::pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
    for (std::int64_t position = 0; position < positions; ++position) {
      // In double precision, because the rounding error of an angle grows with the position.
      const double angle = static_cast<double>(position) * frequency;
      cos[position * half + i] = static_cast<float>(std::cos(angle));
      sin[position * half + i] = static_cast<float>(std::sin(angle));
    }
  }
}

void apply_rope(float* x, const float* cos, const float* sin, std::int64_t rows, std::int64_t heads,
                std::int64_t head_dim) {
  const std::int64_t half = head_dim / 2;
  for (std::int64_t t = 0; t < rows; ++t) {
    const float* c = cos + t * half;
    const float* s = sin + t * half;
    for (std::int64_t h = 0; h < heads; ++h) {
      float* first = x + (t * heads + h) * head_dim;
      float* second = first + half;
      for (std::int64_t i = 0; i < half; ++i) {
        const float a = first[i];
        const float b = second[i];
        first[i] = a * c[i] - b * s[i];
        second[i] = a * s[i] + b * c[i];
      }
    }
  }
}

void attention(const float* q, const float* k, const float* v, float* out,
               const AttentionShape& shape, ThreadPool& pool) {
  const auto [queries, past, heads, kv_heads, head_dim] = shape;
  check(kv_heads > 0 && heads % kv_heads == 0, "attention: kv_heads must divide heads");
  const std::int64_t group = heads / kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  pool.parallel_for(0, queries * heads, 1, [&](std::int64_t begin, std::int64_t end) {
    std::vector<float> scores;
    for (std::int64_t task = begin; task < end; ++task) {
      const std::int64_t t = task / heads;
      const std::int64_t h = task % heads;
      const std::int64_t kv_head = h / group;
      const std::int64_t visible = past + t + 1;
      const float* query = q + task * head_dim;
      float* output = out + task * head_dim;

      scores.resize(static_cast<std::size_t>(visible));
      for (std::int64_t s = 0; s < visible; ++s) {
        const float* key = k + (s * kv_heads + kv_head) * head_dim;
        scores[static_cast<std::size_t>(s)] = dot(query, key, head_dim) * scale;
      }
      softmax(scores);

      std::fill_n(output, head_dim, 0.0f);
      for (std::int64_t s = 0; s < visible; ++s) {
        const float probability = scores[static_cast<std::size_t>(s)];
        const float* value = v + (s * kv_heads + kv_head) * head_dim;
        for (std::int64_t i = 0; i < head_dim; ++i) output[i] += probability * value[i];
      }
    }
  });
}

void gated_silu(const float* gate, const float* up, float* out, std::int64_t n) {
  for (std::int64_t i = 0; i < n; ++i) out[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
}

}  // namespace tensorforge::cpu
