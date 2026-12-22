#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>

#include "tensorforge/tensor.h"

namespace tensorforge {

float half_to_float(std::uint16_t bits);    // IEEE 754 binary16
float bfloat_to_float(std::uint16_t bits);  // bfloat16

// Read-only view of a .safetensors checkpoint. The file is memory-mapped, so opening one is cheap
// and the pages of a tensor are read from disk when it is first used.
class SafetensorsFile {
 public:
  // Validates the whole header, so that later reads cannot leave the mapping.
  explicit SafetensorsFile(const std::filesystem::path& path);

  struct Entry {
    DType dtype;
    Shape shape;
    std::span<const std::byte> bytes;
  };

  const std::map<std::string, Entry, std::less<>>& entries() const { return entries_; }
  const Entry& entry(std::string_view name) const;  // Throws if there is no such tensor.

  // Copies a floating-point tensor into host memory as F32.
  Tensor load_f32(std::string_view name) const;
  // Copies a tensor into host memory in the type it has in the file.
  Tensor load(std::string_view name) const;

 private:
  std::shared_ptr<const void> mapping_;
  std::map<std::string, Entry, std::less<>> entries_;
};

}  // namespace tensorforge
