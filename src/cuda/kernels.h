#pragma once

#include <cstdint>
#include <vector>

#include "tensorforge/attention_batch.h"

// The boundary between the backend, compiled as C++, and the kernels, compiled by nvcc. Pointers
// are device addresses, and all sizes must be positive.
struct CUstream_st;  // The type behind cudaStream_t.

namespace tensorforge::cuda {

enum class LinearKernel { kTiled64, kTiled32, kTiled128, kDot, kNaive };

// out[rows, out_dim] = x[rows, in_dim] * transpose(w[out_dim, in_dim])
struct LinearArguments {
  const float* x;
  const float* w;
  float* out;
  int rows;
  int in_dim;
  int out_dim;
};

// Gathers out[i] = source[rows[i]], or scatters out[rows[i]] = source[i].
struct CopyRowsArguments {
  bool scatter;
  const float* source;
  const int* rows;
  float* out;
  int count;
  int width;
};

// x: [rows, heads, 2 * half]   cos, sin: [max positions, half]
struct RopeArguments {
  float* x;
  const float* cos;
  const float* sin;
  const int* positions;
  int rows;
  int heads;
  int half;
};

struct RmsNormArguments {
  const float* x;
  const float* weight;
  float* out;
  int rows;
  int dim;
  float eps;
};

// `layout` is the output of attention_layout() in device memory.
struct AttentionArguments {
  const float* q;
  const float* k;
  const float* v;
  float* out;
  const int* layout;
  int rows;
  int block_tokens;
  int heads;
  int kv_heads;
  int head_dim;
};

// Flattens a batch for the attention kernel: for each query row, where the blocks of its sequence
// start and how many positions it may see, and after those the blocks of all sequences.
std::vector<std::int32_t> attention_layout(const AttentionBatch& batch);

// Each function queues one kernel on a stream.
class KernelQueue {
 public:
  explicit KernelQueue(CUstream_st* stream) : stream_(stream) {}

  void linear(LinearKernel kernel, const LinearArguments& arguments) const;
  void copy_rows(const CopyRowsArguments& arguments) const;
  void gated_silu(const float* gate, const float* up, float* out, std::int64_t size) const;
  void add(float* target, const float* value, std::int64_t size) const;
  void rope(const RopeArguments& arguments) const;
  void rms_norm(const RmsNormArguments& arguments) const;
  void attention(const AttentionArguments& arguments) const;

 private:
  CUstream_st* stream_;
};

}  // namespace tensorforge::cuda
