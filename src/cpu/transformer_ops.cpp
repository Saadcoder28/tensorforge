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

void apply_rope(float* x, const float* cos, const float* sin,
                std::span<const std::int32_t> positions, std::int64_t heads,
                std::int64_t head_dim) {
  const std::int64_t half = head_dim / 2;
  for (std::int64_t t = 0; t < static_cast<std::int64_t>(positions.size()); ++t) {
    const std::int64_t position = positions[static_cast<std::size_t>(t)];
    const float* c = cos + position * half;
    const float* s = sin + position * half;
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
               const AttentionShape& shape, const AttentionBatch& batch, ThreadPool& pool) {
  const auto [heads, kv_heads, head_dim] = shape;
  check(kv_heads > 0 && heads % kv_heads == 0, "attention: kv_heads must divide heads");
  const std::int64_t group = heads / kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  // One entry per query row, so that threads can share the rows of all sequences evenly.
  struct Row {
    const std::int32_t* blocks;
    std::int64_t visible;  // Positions this row may read.
  };
  std::vector<Row> rows;
  for (const AttentionSequence& sequence : batch.sequences) {
    for (std::int64_t t = sequence.rows; t-- > 0;) {
      rows.push_back({sequence.blocks.data(), sequence.context - t});
    }
  }

  const auto tasks = static_cast<std::int64_t>(rows.size()) * heads;
  pool.parallel_for(0, tasks, 1, [&](std::int64_t begin, std::int64_t end) {
    std::vector<float> scores;
    for (std::int64_t task = begin; task < end; ++task) {
      const Row& row = rows[static_cast<std::size_t>(task / heads)];
      const std::int64_t kv_head = task % heads / group;
      const float* query = q + task * head_dim;
      float* output = out + task * head_dim;
      // Calls visit(position, cache row) for each visible position, one block at a time.
      const auto for_each_position = [&](auto&& visit) {
        for (std::int64_t first = 0; first < row.visible; first += batch.block_tokens) {
          const std::int64_t base = row.blocks[first / batch.block_tokens] * batch.block_tokens;
          const std::int64_t count = std::min(batch.block_tokens, row.visible - first);
          for (std::int64_t i = 0; i < count; ++i) visit(first + i, base + i);
        }
      };

      scores.resize(static_cast<std::size_t>(row.visible));
      for_each_position([&](std::int64_t position, std::int64_t cache_row) {
        const float* key = k + (cache_row * kv_heads + kv_head) * head_dim;
        scores[static_cast<std::size_t>(position)] = dot(query, key, head_dim) * scale;
      });
      softmax(scores);

      std::fill_n(output, head_dim, 0.0f);
      for_each_position([&](std::int64_t position, std::int64_t cache_row) {
        const float probability = scores[static_cast<std::size_t>(position)];
        const float* value = v + (cache_row * kv_heads + kv_head) * head_dim;
        for (std::int64_t i = 0; i < head_dim; ++i) output[i] += probability * value[i];
      });
    }
  });
}

void gated_silu(const float* gate, const float* up, float* out, std::int64_t n) {
  for (std::int64_t i = 0; i < n; ++i) out[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
}

}  // namespace tensorforge::cpu
