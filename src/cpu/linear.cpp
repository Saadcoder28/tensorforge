#include <algorithm>
#include <type_traits>

#include "cpu/linear_tile.h"
#include "tensorforge/cpu/kernels.h"

namespace tensorforge::cpu {
namespace {

template <typename Weight>
void reference(const float* x, const Weight* w, float* out, std::int64_t rows, std::int64_t in_dim,
               std::int64_t out_dim) {
  for (std::int64_t t = 0; t < rows; ++t) {
    for (std::int64_t j = 0; j < out_dim; ++j) {
      double total = 0.0;
      for (std::int64_t i = 0; i < in_dim; ++i) {
        total +=
            static_cast<double>(x[t * in_dim + i]) * static_cast<double>(widen(w[j * in_dim + i]));
      }
      out[t * out_dim + j] = static_cast<float>(total);
    }
  }
}

template <typename Weight>
void tiled(const float* x, const Weight* w, float* out, std::int64_t rows, std::int64_t in_dim,
           std::int64_t out_dim, ThreadPool& pool) {
  if (rows == 0 || out_dim == 0) return;
  const std::int64_t tile = tile_rows(in_dim);

  // Threads split the output columns. Each one owns whole tiles of weights and writes a separate
  // range of columns, so there is nothing to lock.
  const std::int64_t grain = column_grain(rows, in_dim, out_dim);
  pool.parallel_for(0, out_dim, grain, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t first = begin; first < end; first += tile) {
      const std::int64_t last = std::min(end, first + tile);
      const Weight* weights = w + first * in_dim;
      if constexpr (!std::is_same_v<Weight, float>) {
        // Several input rows use the same tile, so it is widened once for all of them.
        if (rows >= kWidenRows) {
          const std::int64_t count = (last - first) * in_dim;
          float* wide = aligned_scratch(count);
          widen_all(weights, wide, count);
          multiply_tile(x, wide, out, rows, in_dim, out_dim, first, last);
          continue;
        }
      }
      multiply_tile(x, weights, out, rows, in_dim, out_dim, first, last);
    }
  });
}

}  // namespace

float dot(const float* a, const float* b, std::int64_t n) { return dot_row(a, b, n); }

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
  reference(x, w, out, rows, in_dim, out_dim);
}
void linear_tiled(const float* x, const float* w, float* out, std::int64_t rows,
                  std::int64_t in_dim, std::int64_t out_dim, ThreadPool& pool) {
  tiled(x, w, out, rows, in_dim, out_dim, pool);
}

void linear_reference(const float* x, const std::uint16_t* w, float* out, std::int64_t rows,
                      std::int64_t in_dim, std::int64_t out_dim) {
  reference(x, w, out, rows, in_dim, out_dim);
}
void linear_tiled(const float* x, const std::uint16_t* w, float* out, std::int64_t rows,
                  std::int64_t in_dim, std::int64_t out_dim, ThreadPool& pool) {
  tiled(x, w, out, rows, in_dim, out_dim, pool);
}

}  // namespace tensorforge::cpu
