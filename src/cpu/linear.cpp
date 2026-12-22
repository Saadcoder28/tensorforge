#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>

#ifdef __AVX512F__
#include <immintrin.h>
#endif

#include "tensorforge/cpu/kernels.h"
#include "tensorforge/safetensors.h"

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

// BF16 is the upper half of an F32, so widening is a shift and changes no value.
Lanes load(const std::uint16_t* values) {
#ifdef __AVX512F__
  // One instruction, where GCC 13 makes five out of the portable code below.
  const __m256i narrow = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values));
  return reinterpret_cast<Lanes>(_mm512_slli_epi32(_mm512_cvtepu16_epi32(narrow), 16));
#else
  using Narrow = std::uint16_t __attribute__((vector_size(kLanes * sizeof(std::uint16_t))));
  using Wide = std::uint32_t __attribute__((vector_size(kLanes * sizeof(std::uint32_t))));
  Narrow narrow;
  std::memcpy(&narrow, values, sizeof(narrow));
  return reinterpret_cast<Lanes>(__builtin_convertvector(narrow, Wide) << 16);
#endif
}

Lanes load_partial(const float* values, std::int64_t count) {
  Lanes lanes = {};
  std::memcpy(&lanes, values, static_cast<std::size_t>(count) * sizeof(float));
  return lanes;
}

Lanes load_partial(const std::uint16_t* values, std::int64_t count) {
  std::uint16_t padded[kLanes] = {};
  std::memcpy(padded, values, static_cast<std::size_t>(count) * sizeof(std::uint16_t));
  return load(padded);
}

// Every loop uses this, so that all of them round in the same way. Left to itself, GCC fused the
// multiplication and the addition in some loops and not in others.
void multiply_add(Lanes& sums, const Lanes& a, const Lanes& b) {
#ifdef __AVX512F__
  sums = reinterpret_cast<Lanes>(_mm512_fmadd_ps(
      reinterpret_cast<__m512>(a), reinterpret_cast<__m512>(b), reinterpret_cast<__m512>(sums)));
#else
  sums += a * b;
#endif
}

// A row is so short that the hardware prefetcher has to start again on each one, and by the time it
// has, the row is over. So the loops ask for the row that comes `distance` elements later. The
// address may lie past the end of the weights, which a prefetch ignores.
template <typename Weight>
void prefetch(const Weight* weights, std::int64_t distance) {
  __builtin_prefetch(
      reinterpret_cast<const void*>(reinterpret_cast<std::uintptr_t>(weights) +
                                    static_cast<std::uintptr_t>(distance) * sizeof(Weight)));
}

float widen(float value) { return value; }
float widen(std::uint16_t value) { return bfloat_to_float(value); }

void widen_all(const std::uint16_t* values, float* wide, std::int64_t count) {
  std::int64_t i = 0;
  for (; i + kLanes <= count; i += kLanes) {
    const Lanes lanes = load(values + i);
    std::memcpy(wide + i, &lanes, sizeof(lanes));
  }
  for (; i < count; ++i) wide[i] = widen(values[i]);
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
// With at least this many input rows, BF16 tiles are widened before use.
constexpr std::int64_t kWidenRows = 4;
// Below this many multiply-adds, waking other threads costs more than they save.
constexpr std::int64_t kSerialWork = 200'000;

// out[j] = dot(x, w[j]) for four consecutive weight rows.
template <typename Weight>
void dot4(const float* x, const Weight* w, std::int64_t n, float* out) {
  const Weight* w0 = w;
  const Weight* w1 = w + n;
  const Weight* w2 = w + 2 * n;
  const Weight* w3 = w + 3 * n;
  Lanes s0 = {};
  Lanes s1 = {};
  Lanes s2 = {};
  Lanes s3 = {};
  std::int64_t i = 0;
  for (; i + kLanes <= n; i += kLanes) {
    for (const Weight* row : {w0, w1, w2, w3}) prefetch(row + i, kUnroll * n);
    const Lanes input = load(x + i);
    multiply_add(s0, input, load(w0 + i));
    multiply_add(s1, input, load(w1 + i));
    multiply_add(s2, input, load(w2 + i));
    multiply_add(s3, input, load(w3 + i));
  }
  if (i < n) {
    const Lanes input = load_partial(x + i, n - i);
    multiply_add(s0, input, load_partial(w0 + i, n - i));
    multiply_add(s1, input, load_partial(w1 + i, n - i));
    multiply_add(s2, input, load_partial(w2 + i, n - i));
    multiply_add(s3, input, load_partial(w3 + i, n - i));
  }
  out[0] = sum_lanes(s0);
  out[1] = sum_lanes(s1);
  out[2] = sum_lanes(s2);
  out[3] = sum_lanes(s3);
}

template <typename Weight>
float dot_row(const float* a, const Weight* b, std::int64_t n) {
  Lanes sums = {};
  std::int64_t i = 0;
  for (; i + kLanes <= n; i += kLanes) multiply_add(sums, load(a + i), load(b + i));
  if (i < n) multiply_add(sums, load_partial(a + i, n - i), load_partial(b + i, n - i));
  return sum_lanes(sums);
}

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

// Multiplies all input rows by weight rows [first, last), which start at `w`.
template <typename Weight>
void multiply_tile(const float* x, const Weight* w, float* out, std::int64_t rows,
                   std::int64_t in_dim, std::int64_t out_dim, std::int64_t first,
                   std::int64_t last) {
  for (std::int64_t t = 0; t < rows; ++t) {
    const float* input = x + t * in_dim;
    float* output = out + t * out_dim;
    std::int64_t j = first;
    for (; j + kUnroll <= last; j += kUnroll) {
      dot4(input, w + (j - first) * in_dim, in_dim, output + j);
    }
    for (; j < last; ++j) output[j] = dot_row(input, w + (j - first) * in_dim, in_dim);
  }
}

template <typename Weight>
void tiled(const float* x, const Weight* w, float* out, std::int64_t rows, std::int64_t in_dim,
           std::int64_t out_dim, ThreadPool& pool) {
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
      const Weight* weights = w + first * in_dim;
      if constexpr (!std::is_same_v<Weight, float>) {
        // Several input rows use the same tile, so it is widened once for all of them.
        if (rows >= kWidenRows) {
          // Elements of this type start at a cache line. From other addresses, every load would
          // touch two lines.
          thread_local std::vector<Lanes> scratch;
          const std::int64_t count = (last - first) * in_dim;
          scratch.resize(static_cast<std::size_t>((count + kLanes - 1) / kLanes));
          float* wide = reinterpret_cast<float*>(scratch.data());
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
