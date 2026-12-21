#include <algorithm>
#include <cstring>

#include "tensorforge/cpu/kernels.h"

namespace tensorforge::cpu {
namespace {

// 16 floats: one AVX-512 register, two AVX registers or four NEON registers. This is a GCC and
// Clang extension that compiles to whatever the target has. Floating-point addition is not
// associative, so a compiler may not split a plain running sum into lanes, and an array of 16
// partial sums tends to be written back to memory on every step. A vector type stays in registers.
constexpr std::int64_t kLanes = 16;
using Lanes = float __attribute__((vector_size(kLanes * sizeof(float))));

Lanes load(const float* values) {
  Lanes lanes;
  std::memcpy(&lanes, values, sizeof(lanes));  // The rows are not aligned to the vector size.
  return lanes;
}

Lanes load_partial(const float* values, std::int64_t count) {
  Lanes lanes = {};
  std::memcpy(&lanes, values, static_cast<std::size_t>(count) * sizeof(float));
  return lanes;
}

float sum_lanes(const Lanes& lanes) {
  float total = 0.0f;
  for (std::int64_t lane = 0; lane < kLanes; ++lane) total += lanes[lane];
  return total;
}

// Weight rows handled per pass over an input row, so that the input is loaded once for all four.
constexpr std::int64_t kUnroll = 4;
// Bytes of weights that one tile may occupy. Chosen to fit a typical L2 cache with room to spare.
constexpr std::int64_t kTileBytes = 256 * 1024;
// Below this many multiply-adds, waking other threads costs more than they save.
constexpr std::int64_t kSerialWork = 200'000;

// out[j] = dot(x, w[j]) for four consecutive weight rows.
void dot4(const float* x, const float* w, std::int64_t n, float* out) {
  const float* w0 = w;
  const float* w1 = w + n;
  const float* w2 = w + 2 * n;
  const float* w3 = w + 3 * n;
  Lanes s0 = {};
  Lanes s1 = {};
  Lanes s2 = {};
  Lanes s3 = {};
  std::int64_t i = 0;
  for (; i + kLanes <= n; i += kLanes) {
    const Lanes input = load(x + i);
    s0 += input * load(w0 + i);
    s1 += input * load(w1 + i);
    s2 += input * load(w2 + i);
    s3 += input * load(w3 + i);
  }
  if (i < n) {
    const Lanes input = load_partial(x + i, n - i);
    s0 += input * load_partial(w0 + i, n - i);
    s1 += input * load_partial(w1 + i, n - i);
    s2 += input * load_partial(w2 + i, n - i);
    s3 += input * load_partial(w3 + i, n - i);
  }
  out[0] = sum_lanes(s0);
  out[1] = sum_lanes(s1);
  out[2] = sum_lanes(s2);
  out[3] = sum_lanes(s3);
}

}  // namespace

float dot(const float* a, const float* b, std::int64_t n) {
  Lanes sums = {};
  std::int64_t i = 0;
  for (; i + kLanes <= n; i += kLanes) sums += load(a + i) * load(b + i);
  if (i < n) sums += load_partial(a + i, n - i) * load_partial(b + i, n - i);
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
  const std::int64_t grain = rows * in_dim * out_dim < kSerialWork ? out_dim : tile;
  pool.parallel_for(0, out_dim, grain, [&](std::int64_t begin, std::int64_t end) {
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
