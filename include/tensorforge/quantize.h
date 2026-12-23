#pragma once

#include <cstdint>

#include "tensorforge/tensor.h"
#include "tensorforge/thread_pool.h"

namespace tensorforge {

// Weights that share a scale are neighbours in a row. Smaller groups are more precise and need more
// scales.
inline constexpr std::int64_t kQuantGroup = 32;

enum class QuantBits : std::uint8_t { k4 = 4, k8 = 8 };

// A matrix of small integers: weight = code * scale of its group. Rows are padded with zeros to
// whole groups, and every row starts at a whole byte.
//   8 bits: one signed byte per weight, from -127 to 127.
//   4 bits: code + 8, from 0 to 15. Byte i of a group holds weight i in its low half and weight
//           i + 16 in its high half, so that a vector load followed by one shift separates them.
// Scales are BF16, which costs half a bit per weight. In all, 8.5 or 4.5 bits per weight.
struct QuantizedMatrix {
  QuantBits bits = QuantBits::k8;
  std::int64_t rows = 0;
  std::int64_t columns = 0;
  Tensor codes;   // U8 [rows, code_bytes()]
  Tensor scales;  // BF16 [rows, groups()]

  std::int64_t groups() const { return (columns + kQuantGroup - 1) / kQuantGroup; }
  std::int64_t code_bytes() const {
    return groups() * kQuantGroup * static_cast<std::int64_t>(bits) / 8;
  }
  std::size_t bytes() const { return codes.bytes() + scales.bytes(); }
};

// Quantizes an F32 host matrix. Each group gets the scale with the smallest squared error among a
// few candidates. Throws if a weight is not finite.
QuantizedMatrix quantize(const Tensor& matrix, QuantBits bits, ThreadPool& pool);

// The F32 matrix that a quantized host matrix stands for.
Tensor dequantize(const QuantizedMatrix& matrix);

}  // namespace tensorforge
