#include "tensorforge/tensor.h"

#include <limits>
#include <new>
#include <utility>

namespace tensorforge {

std::size_t dtype_size(DType dtype) {
  switch (dtype) {
    case DType::kF32:
    case DType::kI32:
      return 4;
    case DType::kF16:
    case DType::kBF16:
      return 2;
    case DType::kU8:
      return 1;
  }
  throw Error("dtype_size: unknown dtype");
}

const char* dtype_name(DType dtype) {
  switch (dtype) {
    case DType::kF32:
      return "F32";
    case DType::kF16:
      return "F16";
    case DType::kBF16:
      return "BF16";
    case DType::kI32:
      return "I32";
    case DType::kU8:
      return "U8";
  }
  return "unknown";
}

std::int64_t element_count(const Shape& shape) {
  // Leaves room to multiply by the element size without overflowing.
  constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max() / 16;
  std::int64_t count = 1;
  for (std::int64_t dim : shape) {
    check(dim >= 0, "element_count: negative dimension");
    if (dim == 0) return 0;
    check(count <= kMax / dim, "element_count: shape is too large");
    count *= dim;
  }
  return count;
}

std::string to_string(const Shape& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) text += ", ";
    text += std::to_string(shape[i]);
  }
  return text + "]";
}

Buffer::Buffer(void* data, std::size_t bytes, DeviceType device, Deleter deleter)
    : data_(data), bytes_(bytes), device_(device), deleter_(std::move(deleter)) {}

Buffer::~Buffer() {
  if (deleter_) deleter_(data_);
}

Tensor::Tensor(std::shared_ptr<Buffer> buffer, std::size_t byte_offset, DType dtype, Shape shape)
    : buffer_(std::move(buffer)),
      byte_offset_(byte_offset),
      dtype_(dtype),
      shape_(std::move(shape)),
      size_(element_count(shape_)) {
  check(buffer_ != nullptr, "Tensor: null buffer");
  check(byte_offset_ % dtype_size(dtype_) == 0, "Tensor: misaligned offset");
  check(byte_offset_ <= buffer_->bytes() && bytes() <= buffer_->bytes() - byte_offset_,
        "Tensor: shape " + to_string(shape_) + " does not fit in its buffer");
}

DeviceType Tensor::device() const {
  check(defined(), "Tensor: undefined tensor");
  return buffer_->device();
}

std::int64_t Tensor::dim(std::size_t axis) const {
  check(axis < shape_.size(), "Tensor::dim: axis out of range");
  return shape_[axis];
}

void* Tensor::raw() const {
  check(defined(), "Tensor: undefined tensor");
  return static_cast<std::byte*>(buffer_->data()) + byte_offset_;
}

Tensor Tensor::slice(std::int64_t begin, std::int64_t count) const {
  check(defined() && !shape_.empty(), "Tensor::slice: needs at least one dimension");
  check(begin >= 0 && count >= 0 && begin <= shape_[0] && count <= shape_[0] - begin,
        "Tensor::slice: range out of bounds");
  Shape shape = shape_;
  shape[0] = count;
  const std::size_t row_bytes = shape_[0] == 0 ? 0 : bytes() / static_cast<std::size_t>(shape_[0]);
  return {buffer_, byte_offset_ + static_cast<std::size_t>(begin) * row_bytes, dtype_,
          std::move(shape)};
}

Tensor Tensor::reshape(Shape shape) const {
  check(defined(), "Tensor: undefined tensor");
  check(element_count(shape) == size_,
        "Tensor::reshape: cannot view " + to_string(shape_) + " as " + to_string(shape));
  return {buffer_, byte_offset_, dtype_, std::move(shape)};
}

Tensor make_host_tensor(DType dtype, Shape shape) {
  constexpr std::align_val_t kAlignment{64};
  const std::size_t bytes = static_cast<std::size_t>(element_count(shape)) * dtype_size(dtype);
  void* data = ::operator new(bytes, kAlignment);
  auto buffer = std::make_shared<Buffer>(
      data, bytes, DeviceType::kCpu, [](void* pointer) { ::operator delete(pointer, kAlignment); });
  return {std::move(buffer), 0, dtype, std::move(shape)};
}

}  // namespace tensorforge
