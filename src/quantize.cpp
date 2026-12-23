#include "tensorforge/quantize.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

#include "tensorforge/cpu/kernels.h"
#include "tensorforge/safetensors.h"

namespace tensorforge {
namespace {

std::uint16_t round_to_bf16(float value) {
  // Adding half of the lowest kept bit rounds to nearest. Scales are far from overflowing.
  return static_cast<std::uint16_t>((std::bit_cast<std::uint32_t>(value) + 0x8000u) >> 16);
}

struct Range {
  float lowest;
  float highest;
};

// Codes for one group, and their squared error.
float encode(const float* weights, float scale, Range range, float* codes) {
  // A group of zeros has scale zero.
  const float inverse = scale == 0.0f ? 0.0f : 1.0f / scale;
  float error = 0.0f;
  for (std::int64_t i = 0; i < kQuantGroup; ++i) {
    codes[i] = std::clamp(std::nearbyint(weights[i] * inverse), range.lowest, range.highest);
    const float difference = weights[i] - codes[i] * scale;
    error += difference * difference;
  }
  return error;
}

void quantize_group(const float* weights, QuantBits bits, std::uint8_t* codes,
                    std::uint16_t* scale_bits) {
  float largest = 0.0f;  // By magnitude, with its sign.
  for (std::int64_t i = 0; i < kQuantGroup; ++i) {
    check(std::isfinite(weights[i]), "quantize: a weight is not finite");
    if (std::abs(weights[i]) > std::abs(largest)) largest = weights[i];
  }
  const bool four = bits == QuantBits::k4;
  const Range range = four ? Range{-8.0f, 7.0f} : Range{-127.0f, 127.0f};
  // With 4 bits, the negative side has one more code, and it goes to the largest weight: a scale
  // may be negative. A smaller scale clips that weight and represents all others more finely, which
  // can be the better trade.
  constexpr float kSteps[] = {8.0f, 7.5f, 7.0f, 8.5f, 9.0f, 9.5f, 10.0f, 11.0f};
  float best_codes[kQuantGroup];
  float best_error = std::numeric_limits<float>::infinity();
  float candidate_codes[kQuantGroup];
  for (std::size_t i = 0; i < (four ? std::size(kSteps) : 1); ++i) {
    const std::uint16_t candidate =
        round_to_bf16(four ? largest / -kSteps[i] : std::abs(largest) / 127.0f);
    const float error = encode(weights, bfloat_to_float(candidate), range, candidate_codes);
    if (error < best_error) {
      best_error = error;
      *scale_bits = candidate;
      std::copy_n(candidate_codes, kQuantGroup, best_codes);
    }
  }
  if (four) {
    for (std::int64_t i = 0; i < kQuantGroup / 2; ++i) {
      const auto low = static_cast<unsigned>(best_codes[i] + 8.0f);
      const auto high = static_cast<unsigned>(best_codes[i + kQuantGroup / 2] + 8.0f);
      codes[i] = static_cast<std::uint8_t>(low | high << 4);
    }
  } else {
    for (std::int64_t i = 0; i < kQuantGroup; ++i) {
      codes[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(best_codes[i]));
    }
  }
}

}  // namespace

QuantizedMatrix quantize(const Tensor& matrix, QuantBits bits, ThreadPool& pool) {
  check(matrix.rank() == 2, "quantize: needs a matrix");
  const float* weights = matrix.host<const float>().data();
  QuantizedMatrix result{bits, matrix.dim(0), matrix.dim(1), {}, {}};
  const std::int64_t groups = result.groups();
  const std::int64_t group_bytes = kQuantGroup * static_cast<std::int64_t>(bits) / 8;
  result.codes = make_host_tensor(DType::kU8, {result.rows, result.code_bytes()});
  result.scales = make_host_tensor(DType::kBF16, {result.rows, groups});
  std::uint8_t* codes = result.codes.host<std::uint8_t>().data();
  std::uint16_t* scales = result.scales.host<std::uint16_t>().data();
  pool.parallel_for(0, result.rows, 64, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t group = begin * groups; group < end * groups; ++group) {
      const std::int64_t row = group / groups;
      const std::int64_t column = group % groups * kQuantGroup;
      float padded[kQuantGroup] = {};
      std::copy_n(weights + row * result.columns + column,
                  std::min(kQuantGroup, result.columns - column), padded);
      quantize_group(padded, bits, codes + group * group_bytes, scales + group);
    }
  });
  return result;
}

Tensor dequantize(const QuantizedMatrix& matrix) {
  const Tensor plain = make_host_tensor(DType::kF32, {matrix.rows, matrix.columns});
  cpu::dequantize_rows(matrix, 0, matrix.rows, plain.host<float>().data());
  return plain;
}

}  // namespace tensorforge
