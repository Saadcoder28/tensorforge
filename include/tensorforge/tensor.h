#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include "tensorforge/error.h"

namespace tensorforge {

enum class DType : std::uint8_t { kF32, kF16, kBF16, kI32, kU8 };
enum class DeviceType : std::uint8_t { kCpu, kCuda };

std::size_t dtype_size(DType dtype);
const char* dtype_name(DType dtype);

using Shape = std::vector<std::int64_t>;

// Product of the dimensions. Throws if a dimension is negative or the product overflows.
std::int64_t element_count(const Shape& shape);
std::string to_string(const Shape& shape);

// One allocation on one device. The deleter belongs to whichever backend made the allocation, so a
// memory pool can take the block back instead of freeing it.
class Buffer {
 public:
  using Deleter = std::function<void(void*)>;

  Buffer(void* data, std::size_t bytes, DeviceType device, Deleter deleter);
  ~Buffer();
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  void* data() const { return data_; }
  std::size_t bytes() const { return bytes_; }
  DeviceType device() const { return device_; }

 private:
  void* data_;
  std::size_t bytes_;
  DeviceType device_;
  Deleter deleter_;
};

// A typed, dense, row-major window onto a Buffer. Copying a Tensor copies the handle, not the data,
// so views made by slice() and reshape() share storage with their source.
class Tensor {
 public:
  Tensor() = default;
  Tensor(std::shared_ptr<Buffer> buffer, std::size_t byte_offset, DType dtype, Shape shape);

  bool defined() const { return buffer_ != nullptr; }
  DType dtype() const { return dtype_; }
  DeviceType device() const;
  const Shape& shape() const { return shape_; }
  std::int64_t dim(std::size_t axis) const;
  std::size_t rank() const { return shape_.size(); }
  std::int64_t size() const { return size_; }
  std::size_t bytes() const { return static_cast<std::size_t>(size_) * dtype_size(dtype_); }

  // A pointer in the address space of device(). Only host code for that device may follow it.
  void* raw() const;

  // Rows [begin, begin + count) of the first dimension. No data is copied.
  Tensor slice(std::int64_t begin, std::int64_t count) const;
  // The same elements in the same order under another shape. No data is copied.
  Tensor reshape(Shape shape) const;

  // Elements of a CPU tensor: float, std::int32_t, std::uint8_t, or std::uint16_t for the bits of
  // BF16. Throws if the tensor is on another device or has another type.
  template <typename T>
  std::span<T> host() const {
    using Value = std::remove_const_t<T>;
    static_assert(std::is_same_v<Value, float> || std::is_same_v<Value, std::int32_t> ||
                  std::is_same_v<Value, std::uint8_t> || std::is_same_v<Value, std::uint16_t>);
    constexpr DType expected = std::is_same_v<Value, float>          ? DType::kF32
                               : std::is_same_v<Value, std::int32_t> ? DType::kI32
                               : std::is_same_v<Value, std::uint8_t> ? DType::kU8
                                                                     : DType::kBF16;
    check(device() == DeviceType::kCpu, "Tensor::host: tensor is not in host memory");
    check(dtype_ == expected, "Tensor::host: element type mismatch");
    return {static_cast<T*>(raw()), static_cast<std::size_t>(size_)};
  }

 private:
  std::shared_ptr<Buffer> buffer_;
  std::size_t byte_offset_ = 0;
  DType dtype_ = DType::kF32;
  Shape shape_;
  std::int64_t size_ = 0;
};

// Allocates uninitialized host memory aligned to a 64-byte cache line.
Tensor make_host_tensor(DType dtype, Shape shape);

}  // namespace tensorforge
