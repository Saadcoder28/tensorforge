#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "cpu/linear_tile.h"
#include "tensorforge/cpu/kernels.h"
#include "tensorforge/quantize.h"

namespace tensorforge::cpu {
namespace {

static_assert(kQuantGroup == 2 * kLanes);

struct Group {
  Lanes first;   // Weights 0 to 15.
  Lanes second;  // Weights 16 to 31.
};

// Both loaders return code * scale, rounded as in a scalar loop. The products with the inputs are
// then the same as for weights that were dequantized beforehand.
struct Bits8 {
  static constexpr std::int64_t kBytes = kQuantGroup;
  static Group load(const std::uint8_t* codes, float scale) {
#ifdef __AVX512F__
    const auto half = [&](const std::uint8_t* from) {
      const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(from));
      return reinterpret_cast<Lanes>(
          _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes)), _mm512_set1_ps(scale)));
    };
    return {half(codes), half(codes + kLanes)};
#else
    using Bytes = std::int8_t __attribute__((vector_size(kLanes)));
    Bytes first;
    Bytes second;
    std::memcpy(&first, codes, sizeof(first));
    std::memcpy(&second, codes + kLanes, sizeof(second));
    return {__builtin_convertvector(first, Lanes) * scale,
            __builtin_convertvector(second, Lanes) * scale};
#endif
  }
};

struct Bits4 {
  static constexpr std::int64_t kBytes = kQuantGroup / 2;
  static Group load(const std::uint8_t* codes, float scale) {
#ifdef __AVX512F__
    // There are only 16 possible weights in a group, and a register holds 16 floats. So the scale
    // is applied to all of them once, and a permutation, which reads the low four bits of each
    // index, looks the weights up.
    const __m512 table =
        _mm512_mul_ps(_mm512_setr_ps(-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7),
                      _mm512_set1_ps(scale));
    const __m512i pairs =
        _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes)));
    return {reinterpret_cast<Lanes>(_mm512_permutexvar_ps(pairs, table)),
            reinterpret_cast<Lanes>(_mm512_permutexvar_ps(_mm512_srli_epi32(pairs, 4), table))};
#else
    using Bytes = std::uint8_t __attribute__((vector_size(kLanes)));
    Bytes pairs;
    std::memcpy(&pairs, codes, sizeof(pairs));
    return {(__builtin_convertvector(pairs & 15, Lanes) - 8.0f) * scale,
            (__builtin_convertvector(pairs >> 4, Lanes) - 8.0f) * scale};
#endif
  }
};

// Rows of a quantized matrix in memory.
struct Rows {
  const std::uint8_t* codes;
  const std::uint16_t* scales;
  std::int64_t groups;
  std::int64_t code_bytes;
};

// out[j] = dot(x, row first + j) for kCount rows. x is padded to whole groups.
template <typename Bits, int kCount>
void dot_rows(const float* x, const Rows& w, std::int64_t first, float* out) {
  const std::uint8_t* codes[kCount];
  const std::uint16_t* scales[kCount];
  Lanes sums[kCount];
  for (int j = 0; j < kCount; ++j) {
    codes[j] = w.codes + (first + j) * w.code_bytes;
    scales[j] = w.scales + (first + j) * w.groups;
    sums[j] = Lanes{};
  }
  for (std::int64_t group = 0; group < w.groups; ++group) {
    const Lanes input_first = load(x + group * kQuantGroup);
    const Lanes input_second = load(x + group * kQuantGroup + kLanes);
    for (int j = 0; j < kCount; ++j) {
      const std::uint8_t* from = codes[j] + group * Bits::kBytes;
      prefetch(from, kUnroll * w.code_bytes);
      const Group weights = Bits::load(from, widen(scales[j][group]));
      multiply_add(sums[j], input_first, weights.first);
      multiply_add(sums[j], input_second, weights.second);
    }
  }
  for (int j = 0; j < kCount; ++j) out[j] = sum_lanes(sums[j]);
}

// Writes rows [first, last) as F32.
template <typename Bits>
void widen_rows(const Rows& w, std::int64_t first, std::int64_t last, std::int64_t columns,
                float* out) {
  for (std::int64_t row = first; row < last; ++row) {
    const std::uint8_t* codes = w.codes + row * w.code_bytes;
    const std::uint16_t* scales = w.scales + row * w.groups;
    for (std::int64_t group = 0; group < w.groups; ++group) {
      const Group weights = Bits::load(codes + group * Bits::kBytes, widen(scales[group]));
      const std::int64_t begin = group * kQuantGroup;
      const std::int64_t count = std::min(kQuantGroup, columns - begin);
      std::memcpy(out + begin, &weights, static_cast<std::size_t>(count) * sizeof(float));
    }
    out += columns;
  }
}

template <typename Bits>
void linear(const float* x, const Rows& w, float* out, std::int64_t rows, std::int64_t in_dim,
            std::int64_t out_dim, ThreadPool& pool) {
  const std::int64_t tile = tile_rows(in_dim);
  const std::int64_t grain = column_grain(rows, in_dim, out_dim);
  const std::int64_t padded_dim = w.groups * kQuantGroup;
  std::vector<float> padded;
  if (rows < kWidenRows && padded_dim != in_dim) {
    padded.resize(static_cast<std::size_t>(rows * padded_dim));
    for (std::int64_t t = 0; t < rows; ++t) {
      std::copy_n(x + t * in_dim, in_dim, padded.data() + t * padded_dim);
    }
  }
  const float* inputs = padded.empty() ? x : padded.data();
  pool.parallel_for(0, out_dim, grain, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t first = begin; first < end; first += tile) {
      const std::int64_t last = std::min(end, first + tile);
      if (rows >= kWidenRows) {  // Many inputs share the cost of widening.
        float* wide = aligned_scratch((last - first) * in_dim);
        widen_rows<Bits>(w, first, last, in_dim, wide);
        multiply_tile(x, wide, out, rows, in_dim, out_dim, first, last);
        continue;
      }
      for (std::int64_t t = 0; t < rows; ++t) {
        const float* input = inputs + t * padded_dim;
        float* output = out + t * out_dim;
        std::int64_t j = first;
        for (; j + kUnroll <= last; j += kUnroll) {
          dot_rows<Bits, kUnroll>(input, w, j, output + j);
        }
        for (; j < last; ++j) dot_rows<Bits, 1>(input, w, j, output + j);
      }
    }
  });
}

Rows rows_of(const QuantizedMatrix& matrix) {
  return {matrix.codes.host<const std::uint8_t>().data(),
          matrix.scales.host<const std::uint16_t>().data(), matrix.groups(), matrix.code_bytes()};
}

}  // namespace

void linear_quantized(const float* x, const QuantizedMatrix& w, float* out, std::int64_t rows,
                      ThreadPool& pool) {
  if (rows == 0 || w.rows == 0) return;
  if (w.bits == QuantBits::k4) {
    linear<Bits4>(x, rows_of(w), out, rows, w.columns, w.rows, pool);
  } else {
    linear<Bits8>(x, rows_of(w), out, rows, w.columns, w.rows, pool);
  }
}

void dequantize_rows(const QuantizedMatrix& matrix, std::int64_t first, std::int64_t count,
                     float* out) {
  if (matrix.bits == QuantBits::k4) {
    widen_rows<Bits4>(rows_of(matrix), first, first + count, matrix.columns, out);
  } else {
    widen_rows<Bits8>(rows_of(matrix), first, first + count, matrix.columns, out);
  }
}

}  // namespace tensorforge::cpu
