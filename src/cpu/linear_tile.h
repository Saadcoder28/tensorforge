#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef __AVX512F__
#include <immintrin.h>
#endif

// Vector helpers and inner loops that the kernels for plain and for quantized weights share.
namespace tensorforge::cpu {

// 16 floats: one AVX-512 register, two AVX registers or four NEON registers. This is a GCC and
// Clang extension that compiles to whatever the target has. Floating-point addition is not
// associative, so a compiler may not split a plain running sum into lanes, and an array of 16
// partial sums tends to be written back to memory on every step. A vector type stays in registers.
inline constexpr std::int64_t kLanes = 16;
using Lanes = float __attribute__((vector_size(kLanes * sizeof(float))));

inline Lanes load(const float* values) {
  Lanes lanes;
  std::memcpy(&lanes, values, sizeof(lanes));  // The rows are not aligned to the vector size.
  return lanes;
}

// BF16 is the upper half of an F32, so widening is a shift and changes no value.
inline Lanes load(const std::uint16_t* values) {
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

inline Lanes load_partial(const float* values, std::int64_t count) {
  Lanes lanes = {};
  std::memcpy(&lanes, values, static_cast<std::size_t>(count) * sizeof(float));
  return lanes;
}

inline Lanes load_partial(const std::uint16_t* values, std::int64_t count) {
  std::uint16_t padded[kLanes] = {};
  std::memcpy(padded, values, static_cast<std::size_t>(count) * sizeof(std::uint16_t));
  return load(padded);
}

// Every loop uses this, so that all of them round in the same way. Left to itself, GCC fused the
// multiplication and the addition in some loops and not in others.
inline void multiply_add(Lanes& sums, const Lanes& a, const Lanes& b) {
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

inline float widen(float value) { return value; }
inline float widen(std::uint16_t value) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16);
}

inline void widen_all(const std::uint16_t* values, float* wide, std::int64_t count) {
  std::int64_t i = 0;
  for (; i + kLanes <= count; i += kLanes) {
    const Lanes lanes = load(values + i);
    std::memcpy(wide + i, &lanes, sizeof(lanes));
  }
  for (; i < count; ++i) wide[i] = widen(values[i]);
}

inline float sum_lanes(const Lanes& lanes) {
  float total = 0.0f;
  for (std::int64_t lane = 0; lane < kLanes; ++lane) total += lanes[lane];
  return total;
}

// Weight rows handled per pass over an input row, so that the input is loaded once for all four.
inline constexpr std::int64_t kUnroll = 4;
// Bytes of weights that one tile may occupy. Chosen to fit a typical L2 cache with room to spare.
inline constexpr std::int64_t kTileBytes = 256 * 1024;
// With at least this many input rows, tiles of BF16 or quantized weights are widened before use.
inline constexpr std::int64_t kWidenRows = 4;
// Below this many multiply-adds, waking other threads costs more than they save.
inline constexpr std::int64_t kSerialWork = 200'000;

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

// Room for `count` floats that start at a cache line. From other addresses, every vector load would
// touch two lines. The contents last until the next call on the same thread.
inline float* aligned_scratch(std::int64_t count) {
  thread_local std::vector<Lanes> scratch;
  scratch.resize(static_cast<std::size_t>((count + kLanes - 1) / kLanes));
  return reinterpret_cast<float*>(scratch.data());
}

// Weight rows per tile: a multiple of kUnroll, so that only the last tile has leftover rows.
inline std::int64_t tile_rows(std::int64_t in_dim) {
  const std::int64_t row_bytes =
      std::max<std::int64_t>(1, in_dim * static_cast<std::int64_t>(sizeof(float)));
  return std::max<std::int64_t>(1, kTileBytes / row_bytes / kUnroll) * kUnroll;
}

// How many output columns a thread takes at a time.
inline std::int64_t column_grain(std::int64_t rows, std::int64_t in_dim, std::int64_t out_dim) {
  return rows * in_dim * out_dim < kSerialWork ? out_dim : tile_rows(in_dim);
}

}  // namespace tensorforge::cpu
