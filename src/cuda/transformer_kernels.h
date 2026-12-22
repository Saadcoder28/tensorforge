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

// Consecutive query rows of one sequence. Row first_row + i sees positions 0..visible+i-1, where
// position p is in cache row blocks[first_block + p / block_tokens] * block_tokens + p %
// block_tokens.
struct AttentionTile {
  int first_row;
  int rows;
  int first_block;
  int visible;
};

__device__ std::int64_t cache_row(const int* blocks, const AttentionTile& tile, int position,
                                  int block_tokens) {
  return static_cast<std::int64_t>(blocks[tile.first_block + position / block_tokens]) *
             block_tokens +
         position % block_tokens;
}

// Causal attention without a score matrix, following the idea of FlashAttention. One thread block
// per query row and head. Its warps share the visible positions out among themselves, and each
// keeps a running softmax: the largest score so far, the sum of the weights relative to that score,
// and the weighted sum of the values. When a larger score arrives, the old sums are scaled down.
// Finally the block combines the partial results of its warps in the same way.
//
// Within a warp, thread `lane` handles elements lane, lane + 32, ... of the head dimension.
//
// Every query row reads its keys and values from global memory on its own. That suits decoding,
// where no two rows of a batch need the same ones. `tiles` must have one row each.
inline constexpr int kAttentionWarps = 8;
inline constexpr int kAttentionThreads = kAttentionWarps * kWarpSize;
inline constexpr int kMaxHeadDim = kAttentionThreads;  // One thread writes each output element.

__global__ void attention_online(const float* q, const float* k, const float* v, float* out,
                                 const AttentionTile* tiles, const int* blocks, int block_tokens,
                                 int heads, int kv_heads, int head_dim) {
  __shared__ float warp_max[kAttentionWarps];
  __shared__ float warp_total[kAttentionWarps];
  __shared__ float warp_values[kAttentionWarps][kMaxHeadDim];

  const int thread = static_cast<int>(threadIdx.x);
  const int lane = thread % kWarpSize;
  const int warp = thread / kWarpSize;
  const int task = static_cast<int>(blockIdx.x);
  const AttentionTile tile = tiles[task / heads];
  const int kv_head = task % heads / (heads / kv_heads);
  const std::int64_t query_offset =
      (static_cast<std::int64_t>(tile.first_row) * heads + task % heads) * head_dim;
  const float* query = q + query_offset;
  const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

  float largest = -INFINITY;
  float total = 0.0f;
  float sums[kMaxHeadDim / kWarpSize] = {};
  for (int position = warp; position < tile.visible; position += kAttentionWarps) {
    const std::int64_t offset =
        (cache_row(blocks, tile, position, block_tokens) * kv_heads + kv_head) * head_dim;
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
  out[query_offset + thread] = value / block_total;
}

// The same computation for up to 32 query rows of a sequence at once, as in a prompt. The rows need
// the same keys and values, so the block reads each of those from global memory once, 32 positions
// at a time, and shares it. One thread block per tile of query rows and head.
//
// The 64 threads form an 8 x 8 grid. For the scores, each owns 4 rows x 4 positions. For the
// values, each owns 4 rows and every eighth element of the head dimension. All rows keep a running
// softmax.
//
// One buffer holds the keys and then the values. With 32 rows and 32 positions, a block needs 37 KB
// of shared memory for kMaxDim = 128 and 21 KB for 64, and smaller blocks let a GPU run more of
// them at once.
inline constexpr int kAttentionTile = 32;
inline constexpr int kAttentionGrid = 8;
inline constexpr int kAttentionTileThreads = kAttentionGrid * kAttentionGrid;

template <int kMaxDim>
__global__ void attention_tiled(const float* q, const float* k, const float* v, float* out,
                                const AttentionTile* tiles, const int* blocks, int block_tokens,
                                int heads, int kv_heads, int head_dim) {
  constexpr int kOwnedElements = kMaxDim / kAttentionGrid;
  constexpr int kOwned = kAttentionTile / kAttentionGrid;  // Rows, or positions, of one thread.
  static_assert(kOwned == 4);                              // As many as one 128-bit load.
  // Indexed [element][row or position], so that a thread reads its four neighbours in one load.
  alignas(16) __shared__ float queries[kMaxDim * kAttentionTile];
  alignas(16) __shared__ float cached[kMaxDim * kAttentionTile];
  alignas(16) __shared__ float weights[kAttentionTile * kAttentionTile];  // [row][position]
  __shared__ float partial_max[kAttentionTile][kAttentionGrid];

  const int thread = static_cast<int>(threadIdx.x);
  const int task = static_cast<int>(blockIdx.x);
  const AttentionTile tile = tiles[task / heads];
  const int head = task % heads;
  const int kv_head = head / (heads / kv_heads);
  const int my_row = thread / kAttentionGrid * kOwned;
  const int column = thread % kAttentionGrid;
  const int my_position = column * kOwned;
  const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
  const std::int64_t stride = static_cast<std::int64_t>(heads) * head_dim;
  const std::int64_t query_offset =
      tile.first_row * stride + static_cast<std::int64_t>(head) * head_dim;

  for (int row = 0; row < kAttentionTile; ++row) {
    for (int i = thread; i < head_dim; i += kAttentionTileThreads) {
      queries[i * kAttentionTile + row] =
          row < tile.rows ? q[query_offset + row * stride + i] : 0.0f;
    }
  }

  float largest[kOwned] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float total[kOwned] = {};
  // Only indexed by loops of fixed length, which the compiler unrolls. Otherwise the sums would
  // live in memory instead of registers.
  float sums[kOwned][kOwnedElements] = {};
  const int visible = tile.visible + tile.rows - 1;  // To the last row.

  const auto load = [&](const float* source, int first) {
    for (int i = 0; i < kAttentionTile; ++i) {
      const bool inside = first + i < visible;
      const std::int64_t offset =
          inside
              ? (cache_row(blocks, tile, first + i, block_tokens) * kv_heads + kv_head) * head_dim
              : 0;
      for (int e = thread; e < head_dim; e += kAttentionTileThreads) {
        // Shared memory starts with arbitrary bits, and a weight of zero times NaN would be NaN.
        cached[e * kAttentionTile + i] = inside ? source[offset + e] : 0.0f;
      }
    }
  };

  for (int first = 0; first < visible; first += kAttentionTile) {
    load(k, first);
    __syncthreads();  // The queries and keys are complete.

    float scores[kOwned][kOwned] = {};
    for (int e = 0; e < head_dim; ++e) {
      const float4 a = load4(queries + e * kAttentionTile + my_row);
      const float4 b = load4(cached + e * kAttentionTile + my_position);
      const float rows[kOwned] = {a.x, a.y, a.z, a.w};
      const float positions[kOwned] = {b.x, b.y, b.z, b.w};
      for (int r = 0; r < kOwned; ++r) {
        for (int p = 0; p < kOwned; ++p) scores[r][p] += rows[r] * positions[p];
      }
    }
    for (int r = 0; r < kOwned; ++r) {
      float row_max = -INFINITY;
      for (int p = 0; p < kOwned; ++p) {
        // Later positions are hidden from the row.
        const bool sees = first + my_position + p < tile.visible + my_row + r;
        scores[r][p] = sees ? scores[r][p] * scale : -INFINITY;
        if (scores[r][p] > row_max) row_max = scores[r][p];
      }
      partial_max[my_row + r][column] = row_max;
    }
    __syncthreads();  // The maxima are complete, and nobody needs the keys any more.

    float keep[kOwned];
    for (int r = 0; r < kOwned; ++r) {
      const float before = largest[r];
      for (int i = 0; i < kAttentionGrid; ++i) {
        if (partial_max[my_row + r][i] > largest[r]) largest[r] = partial_max[my_row + r][i];
      }
      keep[r] = expf(before - largest[r]);  // Zero the first time, when `before` is -infinity.
      for (int p = 0; p < kOwned; ++p) {
        weights[(my_row + r) * kAttentionTile + my_position + p] = expf(scores[r][p] - largest[r]);
      }
    }
    load(v, first);
    __syncthreads();  // The weights and values are complete.

    for (int r = 0; r < kOwned; ++r) {
      total[r] *= keep[r];
      for (int i = 0; i < kOwnedElements; ++i) sums[r][i] *= keep[r];
    }
    for (int p = 0; p < kAttentionTile && first + p < visible; p += kOwned) {
      float row_weights[kOwned][kOwned];
      for (int r = 0; r < kOwned; ++r) {
        const float4 w = load4(weights + (my_row + r) * kAttentionTile + p);
        row_weights[r][0] = w.x;
        row_weights[r][1] = w.y;
        row_weights[r][2] = w.z;
        row_weights[r][3] = w.w;
        total[r] += w.x + w.y + w.z + w.w;
      }
      for (int i = 0; i < kOwnedElements; ++i) {
        const int e = i * kAttentionGrid + column;
        if (e >= head_dim) continue;
        const float4 value = load4(cached + e * kAttentionTile + p);
        for (int r = 0; r < kOwned; ++r) {
          sums[r][i] += row_weights[r][0] * value.x + row_weights[r][1] * value.y +
                        row_weights[r][2] * value.z + row_weights[r][3] * value.w;
        }
      }
    }
    __syncthreads();  // Everyone is done reading before the next keys overwrite the values.
  }

  for (int r = 0; r < kOwned && my_row + r < tile.rows; ++r) {
    for (int i = 0; i < kOwnedElements; ++i) {
      const int e = i * kAttentionGrid + column;
      if (e < head_dim) out[query_offset + (my_row + r) * stride + e] = sums[r][i] / total[r];
    }
  }
}

}  // namespace tensorforge::cuda
