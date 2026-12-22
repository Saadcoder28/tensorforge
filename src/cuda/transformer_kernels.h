#pragma once

#include <cstdint>

#include "cuda/kernel_common.h"

// Kernels for everything in a transformer except matrix products. All tensors are dense, row-major
// and F32. Include cuda/device.h first, or tests/cuda_emulation.h to run them on the host.
namespace tensorforge::cuda {

// For kernels that treat every element alike. Threads take consecutive elements.
inline constexpr int kElementThreads = 256;

__device__ std::int64_t element_index() {
  return static_cast<std::int64_t>(blockIdx.x) * kElementThreads + static_cast<int>(threadIdx.x);
}

// Gather: out[i] = source[rows[i]]. Scatter: out[rows[i]] = source[i].
template <bool kScatter>
__global__ void copy_rows(const float* source, const int* rows, float* out, int count, int width) {
  const std::int64_t element = element_index();
  if (element >= static_cast<std::int64_t>(count) * width) return;
  const std::int64_t row = element / width;
  const std::int64_t selected = rows[row] * static_cast<std::int64_t>(width) + element % width;
  if constexpr (kScatter) {
    out[selected] = source[element];
  } else {
    out[element] = source[selected];
  }
}

__global__ void gated_silu(const float* gate, const float* up, float* out, std::int64_t size) {
  const std::int64_t i = element_index();
  if (i < size) out[i] = gate[i] / (1.0f + expf(-gate[i])) * up[i];
}

__global__ void add(float* target, const float* value, std::int64_t size) {
  const std::int64_t i = element_index();
  if (i < size) target[i] += value[i];
}

// Rotates x[rows, heads, 2 * half] in place. Each thread owns one pair of elements.
__global__ void apply_rope(float* x, const float* cos, const float* sin, const int* positions,
                           int rows, int heads, int half) {
  const std::int64_t pair = element_index();
  const std::int64_t pairs_per_row = static_cast<std::int64_t>(heads) * half;
  if (pair >= rows * pairs_per_row) return;
  const std::int64_t angle =
      positions[pair / pairs_per_row] * static_cast<std::int64_t>(half) + pair % half;
  float* first = x + pair / half * (2 * half) + pair % half;
  float* second = first + half;
  const float a = *first;
  const float b = *second;
  *first = a * cos[angle] - b * sin[angle];
  *second = a * sin[angle] + b * cos[angle];
}

// One warp per row. The shuffles in warp_sum make every thread wait until the whole row has been
// read, so `out` may be `x`.
inline constexpr int kNormWarps = 8;
inline constexpr int kNormThreads = kNormWarps * kWarpSize;

__global__ void rms_norm(const float* x, const float* weight, float* out, int rows, int dim,
                         float eps) {
  const int thread = static_cast<int>(threadIdx.x);
  const int lane = thread % kWarpSize;
  const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * kNormWarps + thread / kWarpSize;
  if (row >= rows) return;
  const float* input = x + row * dim;
  float squares = 0.0f;
  for (int i = lane; i < dim; i += kWarpSize) squares += input[i] * input[i];
  const float scale = 1.0f / sqrtf(warp_sum(squares) / static_cast<float>(dim) + eps);
  for (int i = lane; i < dim; i += kWarpSize) out[row * dim + i] = input[i] * scale * weight[i];
}

// What one query row may see: positions 0..visible-1 of its sequence, where position p is in cache
// row blocks[first_block + p / block_tokens] * block_tokens + p % block_tokens.
struct AttentionRow {
  int first_block;
  int visible;
};

// Causal attention without a score matrix, following the idea of FlashAttention. One thread block
// per query row and head. Its warps share the visible positions out among themselves, and each
// keeps a running softmax: the largest score so far, the sum of the weights relative to that score,
// and the weighted sum of the values. When a larger score arrives, the old sums are scaled down.
// Finally the block combines the partial results of its warps in the same way.
//
// Within a warp, thread `lane` handles elements lane, lane + 32, ... of the head dimension.
//
// Every query row reads its keys and values from global memory on its own. That suits decoding. A
// long prompt would gain from sharing tiles of keys between query rows.
inline constexpr int kAttentionWarps = 8;
inline constexpr int kAttentionThreads = kAttentionWarps * kWarpSize;
inline constexpr int kMaxHeadDim = kAttentionThreads;  // One thread writes each output element.

__global__ void attention_online(const float* q, const float* k, const float* v, float* out,
                                 const AttentionRow* rows, const int* blocks, int block_tokens,
                                 int heads, int kv_heads, int head_dim) {
  __shared__ float warp_max[kAttentionWarps];
  __shared__ float warp_total[kAttentionWarps];
  __shared__ float warp_values[kAttentionWarps][kMaxHeadDim];

  const int thread = static_cast<int>(threadIdx.x);
  const int lane = thread % kWarpSize;
  const int warp = thread / kWarpSize;
  const int task = static_cast<int>(blockIdx.x);
  const AttentionRow row = rows[task / heads];
  const int kv_head = task % heads / (heads / kv_heads);
  const float* query = q + static_cast<std::int64_t>(task) * head_dim;
  const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

  float largest = -INFINITY;
  float total = 0.0f;
  float sums[kMaxHeadDim / kWarpSize] = {};
  for (int position = warp; position < row.visible; position += kAttentionWarps) {
    const std::int64_t cache_row =
        static_cast<std::int64_t>(blocks[row.first_block + position / block_tokens]) *
            block_tokens +
        position % block_tokens;
    const std::int64_t offset = (cache_row * kv_heads + kv_head) * head_dim;
    float product = 0.0f;
    for (int i = lane; i < head_dim; i += kWarpSize) product += query[i] * k[offset + i];
    const float score = warp_sum(product) * scale;

    float weight = 1.0f;
    float keep = 1.0f;
    if (score > largest) {
      keep = expf(largest - score);  // Zero the first time, when `largest` is -infinity.
      largest = score;
    } else {
      weight = expf(score - largest);
    }
    total = total * keep + weight;
    for (int i = lane; i < head_dim; i += kWarpSize) {
      sums[i / kWarpSize] = sums[i / kWarpSize] * keep + weight * v[offset + i];
    }
  }

  if (lane == 0) {
    warp_max[warp] = largest;
    warp_total[warp] = total;
  }
  for (int i = lane; i < head_dim; i += kWarpSize) warp_values[warp][i] = sums[i / kWarpSize];
  __syncthreads();  // All partial results are in shared memory.

  if (thread >= head_dim) return;
  float block_max = warp_max[0];
  for (int i = 1; i < kAttentionWarps; ++i) {
    if (warp_max[i] > block_max) block_max = warp_max[i];
  }
  float block_total = 0.0f;
  float value = 0.0f;
  for (int i = 0; i < kAttentionWarps; ++i) {
    const float keep = expf(warp_max[i] - block_max);  // Zero for a warp without positions.
    block_total += keep * warp_total[i];
    value += keep * warp_values[i][thread];
  }
  out[static_cast<std::int64_t>(task) * head_dim + thread] = value / block_total;
}

}  // namespace tensorforge::cuda
