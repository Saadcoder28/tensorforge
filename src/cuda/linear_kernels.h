#pragma once

#include <cstdint>

// Kernels for out[rows, out_dim] = x[rows, in_dim] * transpose(w[out_dim, in_dim]). Include
// cuda/device.h first, or tests/cuda_emulation.h to run them on the host.
//
// Both operands are contiguous along in_dim, the dimension that is summed over. kVector selects
// 128-bit loads, which need in_dim to be a multiple of 4 and both matrices aligned to 16 bytes.
namespace tensorforge::cuda {

inline constexpr int kWarpSize = 32;

// One thread per output element, reading both operands from global memory. Every element of x is
// read out_dim times and every weight `rows` times. This is the baseline the others must beat.
inline constexpr int kNaiveThreads = 256;

__global__ void linear_naive(const float* x, const float* w, float* out, int rows, int in_dim,
                             int out_dim) {
  const std::int64_t element =
      static_cast<std::int64_t>(blockIdx.x) * kNaiveThreads + static_cast<int>(threadIdx.x);
  if (element >= static_cast<std::int64_t>(rows) * out_dim) return;
  const float* x_row = x + element / out_dim * in_dim;
  const float* w_row = w + element % out_dim * in_dim;
  float sum = 0.0f;
  for (int k = 0; k < in_dim; ++k) sum += x_row[k] * w_row[k];
  out[element] = sum;
}

// One warp per weight row, for few input rows. The 32 threads split the row, each keeps a partial
// sum per input row, and shuffles add the partial sums up. A weight is read once for kDotRows input
// rows, and no work is spent on rows that do not exist.
inline constexpr int kDotRows = 4;
inline constexpr int kDotWarps = 8;
inline constexpr int kDotThreads = kDotWarps * kWarpSize;

template <bool kVector>
__global__ void linear_dot(const float* x, const float* w, float* out, int rows, int in_dim,
                           int out_dim) {
  const int thread = static_cast<int>(threadIdx.x);
  const int lane = thread % kWarpSize;
  const int column = static_cast<int>(blockIdx.x) * kDotWarps + thread / kWarpSize;
  if (column >= out_dim) return;  // The whole warp leaves, so no shuffle waits for it.
  const int first_row = static_cast<int>(blockIdx.y) * kDotRows;
  const int count = rows - first_row < kDotRows ? rows - first_row : kDotRows;
  const float* x_rows = x + static_cast<std::int64_t>(first_row) * in_dim;
  const float* w_row = w + static_cast<std::int64_t>(column) * in_dim;

  float sums[kDotRows] = {};
  if constexpr (kVector) {
    for (int k = lane * 4; k < in_dim; k += kWarpSize * 4) {
      const float4 b = load4(w_row + k);
      for (int row = 0; row < count; ++row) {
        const float4 a = load4(x_rows + static_cast<std::int64_t>(row) * in_dim + k);
        sums[row] += a.x * b.x;
        sums[row] += a.y * b.y;
        sums[row] += a.z * b.z;
        sums[row] += a.w * b.w;
      }
    }
  } else {
    for (int k = lane; k < in_dim; k += kWarpSize) {
      for (int row = 0; row < count; ++row) {
        sums[row] += x_rows[static_cast<std::int64_t>(row) * in_dim + k] * w_row[k];
      }
    }
  }

  for (int row = 0; row < count; ++row) {
    float sum = sums[row];
    for (int distance = kWarpSize / 2; distance > 0; distance /= 2) {
      sum += __shfl_xor_sync(0xffffffffu, sum, distance);
    }
    if (lane == 0) out[static_cast<std::int64_t>(first_row + row) * out_dim + column] = sum;
  }
}

// Copies the kTileRows x kDepth tile at (first_row, first_k) of a [rows, in_dim] matrix to shared
// memory, transposed, so that the values a thread needs for one k are next to each other. Entries
// outside the matrix become zero, which lets the arithmetic ignore partial tiles.
template <int kTileRows, int kDepth, int kThreads, bool kVector>
__device__ void load_tile(const float* matrix, int rows, int in_dim, int first_row, int first_k,
                          float* tile) {
  constexpr int kWidth = kVector ? 4 : 1;
  for (int i = static_cast<int>(threadIdx.x); i < kTileRows * kDepth / kWidth; i += kThreads) {
    const int row = i / (kDepth / kWidth);
    const int k = i % (kDepth / kWidth) * kWidth;
    const bool inside = first_row + row < rows && first_k + k < in_dim;
    const float* source =
        matrix + static_cast<std::int64_t>(first_row + row) * in_dim + (first_k + k);
    if constexpr (kVector) {
      const float4 values = inside ? load4(source) : float4{};
      tile[k * kTileRows + row] = values.x;
      tile[(k + 1) * kTileRows + row] = values.y;
      tile[(k + 2) * kTileRows + row] = values.z;
      tile[(k + 3) * kTileRows + row] = values.w;
    } else {
      tile[k * kTileRows + row] = inside ? *source : 0.0f;
    }
  }
}

// One thread block per kBlockRows x kBlockColumns tile of the output. The block walks along in_dim
// in steps of kDepth and copies the two input tiles to shared memory, so all its threads share one
// read from global memory. Each thread keeps an 8 x 8 output tile in registers and adds one outer
// product per k: 16 values read from shared memory feed 64 multiply-adds.
//
// A block always does the work of kBlockRows rows. Its duration is therefore a staircase in `rows`,
// which is the effect the scheduler wants to exploit.
inline constexpr int kRegisterTile = 8;
inline constexpr int kTileDepth = 16;

template <int kBlockRows, int kBlockColumns>
inline constexpr int kTiledThreads = (kBlockRows / kRegisterTile) * (kBlockColumns / kRegisterTile);

template <int kBlockRows, int kBlockColumns, bool kVector>
__global__ void linear_tiled(const float* x, const float* w, float* out, int rows, int in_dim,
                             int out_dim) {
  constexpr int kThreads = kTiledThreads<kBlockRows, kBlockColumns>;
  constexpr int kTilesPerRow = kBlockColumns / kRegisterTile;
  alignas(16) __shared__ float x_tile[kTileDepth * kBlockRows];
  alignas(16) __shared__ float w_tile[kTileDepth * kBlockColumns];

  const int thread = static_cast<int>(threadIdx.x);
  const int first_row = static_cast<int>(blockIdx.y) * kBlockRows;
  const int first_column = static_cast<int>(blockIdx.x) * kBlockColumns;
  const int my_row = thread / kTilesPerRow * kRegisterTile;
  const int my_column = thread % kTilesPerRow * kRegisterTile;

  float sums[kRegisterTile][kRegisterTile] = {};
  for (int first_k = 0; first_k < in_dim; first_k += kTileDepth) {
    load_tile<kBlockRows, kTileDepth, kThreads, kVector>(x, rows, in_dim, first_row, first_k,
                                                         x_tile);
    load_tile<kBlockColumns, kTileDepth, kThreads, kVector>(w, out_dim, in_dim, first_column,
                                                            first_k, w_tile);
    __syncthreads();  // Both tiles are complete before anyone reads them.
    for (int k = 0; k < kTileDepth; ++k) {
      const float* a = x_tile + k * kBlockRows + my_row;
      const float* b = w_tile + k * kBlockColumns + my_column;
      const float4 a0 = load4(a);
      const float4 a1 = load4(a + 4);
      const float4 b0 = load4(b);
      const float4 b1 = load4(b + 4);
      const float a_values[kRegisterTile] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const float b_values[kRegisterTile] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
      for (int i = 0; i < kRegisterTile; ++i) {
        for (int j = 0; j < kRegisterTile; ++j) sums[i][j] += a_values[i] * b_values[j];
      }
    }
    __syncthreads();  // Everyone is done reading before the next tiles overwrite these.
  }

  for (int i = 0; i < kRegisterTile; ++i) {
    const int row = first_row + my_row + i;
    if (row >= rows) break;
    for (int j = 0; j < kRegisterTile; ++j) {
      const int column = first_column + my_column + j;
      if (column >= out_dim) break;
      out[static_cast<std::int64_t>(row) * out_dim + column] = sums[i][j];
    }
  }
}

}  // namespace tensorforge::cuda
