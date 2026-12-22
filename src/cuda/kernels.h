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

enum class AttentionKernel {
  kMixed,   // Tiles for prompts, and one row at a time for decoding.
  kOnline,  // One row at a time.
  kTiled,   // Tiles for everything, even for single rows.
};

// Which query rows each kernel handles. `data` lists the AttentionTiles of the tiled kernel, then
// those of the online kernel, and then the cache blocks of all sequences.
struct AttentionLayout {
  std::vector<std::int32_t> data;
  int tiled = 0;
  int online = 0;
};
AttentionLayout attention_layout(AttentionKernel kernel, const AttentionBatch& batch,
                                 std::int64_t head_dim);

// `layout` is AttentionLayout::data in device memory.
struct AttentionArguments {
  const float* q;
  const float* k;
  const float* v;
  float* out;
  const int* layout;
  int tiled;
  int online;
  int block_tokens;
  int heads;
  int kv_heads;
  int head_dim;
};

// Each function queues its kernels on a stream.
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
