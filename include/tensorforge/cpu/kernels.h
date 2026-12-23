#pragma once

#include <cstdint>
#include <span>

#include "tensorforge/attention_batch.h"
#include "tensorforge/quantize.h"
#include "tensorforge/thread_pool.h"

// CPU kernels on raw row-major float arrays. They know nothing about tensors or models, which keeps
// each one easy to test on its own and to compare with its GPU counterpart.
namespace tensorforge::cpu {

// c[m, n] = a[m, k] * b[k, n]. A plain triple loop that sums in double precision. It is the oracle
// for the faster kernels and is too slow for a model.
void matmul_reference(const float* a, const float* b, float* c, std::int64_t m, std::int64_t k,
                      std::int64_t n);

// out[rows, out_dim] = x[rows, in_dim] * transpose(w[out_dim, in_dim]). Checkpoints store linear
// layers this way round, so each output is a dot product of two contiguous rows. Weights are F32,
// or BF16 as std::uint16_t. The arithmetic is F32 in both cases, so BF16 weights give exactly the
// result of the same weights widened beforehand.
void linear_reference(const float* x, const float* w, float* out, std::int64_t rows,
                      std::int64_t in_dim, std::int64_t out_dim);
void linear_reference(const float* x, const std::uint16_t* w, float* out, std::int64_t rows,
                      std::int64_t in_dim, std::int64_t out_dim);

// The same product, tiled so that a block of weight rows stays in cache while every input row uses
// it, with vectorizable inner loops and threads.
void linear_tiled(const float* x, const float* w, float* out, std::int64_t rows,
                  std::int64_t in_dim, std::int64_t out_dim, ThreadPool& pool);
void linear_tiled(const float* x, const std::uint16_t* w, float* out, std::int64_t rows,
                  std::int64_t in_dim, std::int64_t out_dim, ThreadPool& pool);

// out[rows, w.rows] = x[rows, w.columns] * transpose(w). Weights are turned into F32 in registers,
// so this gives exactly the result of linear_tiled on dequantize(w), for any number of rows.
void linear_quantized(const float* x, const QuantizedMatrix& w, float* out, std::int64_t rows,
                      ThreadPool& pool);

// Writes rows [first, first + count) of the matrix as F32.
void dequantize_rows(const QuantizedMatrix& matrix, std::int64_t first, std::int64_t count,
                     float* out);

float dot(const float* a, const float* b, std::int64_t n);

// In-place softmax. Subtracts the maximum first, so large logits cannot overflow. An entry of -inf
// gets probability zero. Throws if the values are empty, or if the maximum is not finite.
void softmax(std::span<float> values);

// out = x / sqrt(mean(x^2) + eps) * weight, for each of `rows` rows. `out` may alias `x`.
void rms_norm(const float* x, const float* weight, float* out, std::int64_t rows, std::int64_t dim,
              float eps);

// Fills cos[positions, head_dim / 2] and sin[...] with the angles position / theta^(2i / head_dim).
void rope_table(float* cos, float* sin, std::int64_t positions, std::int64_t head_dim,
                double theta);

// Rotates x[rows, heads, head_dim] in place. Row t uses row positions[t] of the tables. Element i
// pairs with element i + head_dim / 2, which is the layout of Hugging Face Llama checkpoints.
void apply_rope(float* x, const float* cos, const float* sin,
                std::span<const std::int32_t> positions, std::int64_t heads, std::int64_t head_dim);

struct AttentionShape {
  std::int64_t heads;     // Query heads.
  std::int64_t kv_heads;  // Key and value heads. Must divide `heads`.
  std::int64_t head_dim;
};

// Causal scaled dot-product attention with grouped key/value heads, over a batch of sequences.
//   q, out: [total query rows, heads, head_dim]   k, v: [cache rows, kv_heads, head_dim]
// The query at position p reads its own sequence's keys 0..p only, so no mask is materialized.
void attention(const float* q, const float* k, const float* v, float* out,
               const AttentionShape& shape, const AttentionBatch& batch, ThreadPool& pool);

// out[i] = silu(gate[i]) * up[i], where silu(z) = z * sigmoid(z). `out` may alias either input.
void gated_silu(const float* gate, const float* up, float* out, std::int64_t n);

}  // namespace tensorforge::cpu
