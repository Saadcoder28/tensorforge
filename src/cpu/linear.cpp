#include <algorithm>

#include "tensorforge/cpu/kernels.h"

namespace tensorforge::cpu {
namespace {

// Partial sums per dot product. Floating-point addition is not associative, so the compiler may not
// split one running sum into SIMD lanes by itself. Writing the lanes out makes that split explicit.
// 16 floats fill one AVX-512 register, two AVX2 registers or four NEON registers.
constexpr std::int64_t kLanes = 16;
// Weight rows handled per pass over an input row, so that the input is loaded once for all four.
constexpr std::int64_t kUnroll = 4;
// Bytes of weights that one tile may occupy. Chosen to fit a typical L2 cache with room to spare.
constexpr std::int64_t kTileBytes = 256 * 1024;

float sum_lanes(const float* lanes) {
  float total = 0.0f;
  for (std::int64_t lane = 0; lane < kLanes; ++lane) total += lanes[lane];
  return total;
}

// out[j] = dot(x, w[j]) for four consecutive weight rows.
void dot4(const float* x, const float* w, std::int64_t n, float* out) {
  const float* w0 = w;
  const float* w1 = w + n;
  const float* w2 = w + 2 * n;
  const float* w3 = w + 3 * n;
  float s0[kLanes] = {};
  float s1[kLanes] = {};
  float s2[kLanes] = {};
  float s3[kLanes] = {};
  std::int64_t i = 0;
  for (; i + kLanes <= n; i += kLanes) {
    for (std::int64_t lane = 0; lane < kLanes; ++lane) s0[lane] += x[i + lane] * w0[i + lane];
    for (std::int64_t lane = 0; lane < kLanes; ++lane) s1[lane] += x[i + lane] * w1[i + lane];
    for (std::int64_t lane = 0; lane < kLanes; ++lane) s2[lane] += x[i + lane] * w2[i + lane];
    for (std::int64_t lane = 0; lane < kLanes; ++lane) s3[lane] += x[i + lane] * w3[i + lane];
  }
  for (std::int64_t lane = 0; i < n; ++i, ++lane) {
    s0[lane] += x[i] * w0[i];
    s1[lane] += x[i] * w1[i];
    s2[lane] += x[i] * w2[i];
    s3[lane] += x[i] * w3[i];
  }
  out[0] = sum_lanes(s0);
  out[1] = sum_lanes(s1);
  out[2] = sum_lanes(s2);
  out[3] = sum_lanes(s3);
}

}  // namespace

float dot(const float* a, const float* b, std::int64_t n) {
  float sums[kLanes] = {};
  std::int64_t i = 0;
  for (; i + kLanes <= n; i += kLanes) {
    for (std::int64_t lane = 0; lane < kLanes; ++lane) sums[lane] += a[i + lane] * b[i + lane];
  }
  for (std::int64_t lane = 0; i < n; ++i, ++lane) sums[lane] += a[i] * b[i];
  return sum_lanes(sums);
}

void matmul_reference(const float* a, const float* b, float* c, std::int64_t m, std::int64_t k,
                      std::int64_t n) {
  for (std::int64_t i = 0; i < m; ++i) {
    for (std::int64_t j = 0; j < n; ++j) {
      double total = 0.0;
      for (std::int64_t p = 0; p < k; ++p) {
        total += static_cast<double>(a[i * k + p]) * static_cast<double>(b[p * n + j]);
      }
      c[i * n + j] = static_cast<float>(total);
    }
  }
}

void linear_reference(const float* x, const float* w, float* out, std::int64_t rows,
                      std::int64_t in_dim, std::int64_t out_dim) {
  for (std::int64_t t = 0; t < rows; ++t) {
    for (std::int64_t j = 0; j < out_dim; ++j) {
      double total = 0.0;
      for (std::int64_t i = 0; i < in_dim; ++i) {
        total += static_cast<double>(x[t * in_dim + i]) * static_cast<double>(w[j * in_dim + i]);
      }
      out[t * out_dim + j] = static_cast<float>(total);
    }
  }
}

void linear_tiled(const float* x, const float* w, float* out, std::int64_t rows,
                  std::int64_t in_dim, std::int64_t out_dim, ThreadPool& pool) {
  if (rows == 0 || out_dim == 0) return;
  const std::int64_t row_bytes =
      std::max<std::int64_t>(1, in_dim * static_cast<std::int64_t>(sizeof(float)));
  // A multiple of kUnroll, so that only the last tile has leftover rows.
  const std::int64_t tile = std::max<std::int64_t>(1, kTileBytes / row_bytes / kUnroll) * kUnroll;

  // Threads split the output columns. Each one owns whole tiles of weights and writes a separate
  // range of columns, so there is nothing to lock.
  pool.parallel_for(0, out_dim, tile, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t first = begin; first < end; first += tile) {
      const std::int64_t last = std::min(end, first + tile);
      for (std::int64_t t = 0; t < rows; ++t) {
        const float* input = x + t * in_dim;
        float* output = out + t * out_dim;
        std::int64_t j = first;
        for (; j + kUnroll <= last; j += kUnroll) dot4(input, w + j * in_dim, in_dim, output + j);
        for (; j < last; ++j) output[j] = dot(input, w + j * in_dim, in_dim);
      }
    }
  });
}

}  // namespace tensorforge::cpu
