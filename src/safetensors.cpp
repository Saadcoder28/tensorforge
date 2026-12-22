#include "tensorforge/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <bit>
#include <cstring>
#include <optional>
#include <string_view>
#include <utility>

#include "tensorforge/json.h"

namespace tensorforge {
namespace {

static_assert(std::endian::native == std::endian::little,
              "safetensors data is little-endian and is used without byte swapping");

constexpr std::uint64_t kMaxHeaderBytes = 100'000'000;  // Limit from the format's own reader.

struct Mapping {
  std::shared_ptr<const void> owner;
  std::span<const std::byte> bytes;
};

Mapping map_file(const std::filesystem::path& path) {
  const int descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  check(descriptor >= 0, "cannot open " + path.string());
  struct stat info {};
  if (::fstat(descriptor, &info) != 0 || info.st_size <= 0) {
    ::close(descriptor);
    throw Error("cannot read " + path.string());
  }
  const auto size = static_cast<std::size_t>(info.st_size);
  void* address = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, descriptor, 0);
  ::close(descriptor);  // The mapping keeps the file alive.
  check(address != MAP_FAILED, "cannot map " + path.string());
  std::shared_ptr<const void> owner(
      address, [size](const void* pointer) { ::munmap(const_cast<void*>(pointer), size); });
  return {std::move(owner), {static_cast<const std::byte*>(address), size}};
}

std::optional<DType> parse_dtype(std::string_view name) {
  for (DType dtype : {DType::kF32, DType::kF16, DType::kBF16, DType::kI32}) {
    if (name == dtype_name(dtype)) return dtype;
  }
  return std::nullopt;
}

}  // namespace

float bfloat_to_float(std::uint16_t bits) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

float half_to_float(std::uint16_t bits) {
  const std::uint32_t sign = (bits & 0x8000u) << 16;
  const std::uint32_t exponent = (bits >> 10) & 0x1Fu;
  const std::uint32_t mantissa = bits & 0x3FFu;
  if (exponent == 0) {  // Zero or subnormal: mantissa * 2^-24, exact in F32.
    const float magnitude = static_cast<float>(mantissa) * 0x1p-24f;
    return sign != 0 ? -magnitude : magnitude;
  }
  // Rebias the exponent from 15 to 127. Infinity and NaN keep an all-ones exponent.
  const std::uint32_t wide = exponent == 0x1F ? 0xFFu : exponent + 112;
  return std::bit_cast<float>(sign | (wide << 23) | (mantissa << 13));
}

SafetensorsFile::SafetensorsFile(const std::filesystem::path& path) {
  // Layout: u64 header size, JSON header, then the data that the header's offsets index into.
  const Mapping file = map_file(path);
  mapping_ = file.owner;
  const std::string where = path.string() + ": ";
  std::uint64_t header_bytes = 0;
  check(file.bytes.size() >= sizeof(header_bytes), where + "file is too short");
  std::memcpy(&header_bytes, file.bytes.data(), sizeof(header_bytes));
  check(header_bytes <= kMaxHeaderBytes && header_bytes <= file.bytes.size() - sizeof(header_bytes),
        where + "invalid header size");

  const auto header = file.bytes.subspan(sizeof(header_bytes), header_bytes);
  const auto data = file.bytes.subspan(sizeof(header_bytes) + header_bytes);
  const json::Value root =
      json::parse({reinterpret_cast<const char*>(header.data()), header.size()});
  for (const json::Member& member : root.as_object()) {
    if (member.key == "__metadata__") continue;
    const std::string tensor = where + "tensor \"" + member.key + "\" ";
    const std::string& type = member.value.at("dtype").as_string();
    const std::optional<DType> dtype = parse_dtype(type);
    if (!dtype) continue;  // Unused by any model we load. entry() reports it if one asks.

    Shape shape;
    for (const json::Value& dim : member.value.at("shape").as_array()) {
      shape.push_back(dim.as_int());
    }
    const json::Value::Array& offsets = member.value.at("data_offsets").as_array();
    check(offsets.size() == 2, tensor + "has invalid offsets");
    const std::int64_t begin = offsets[0].as_int();
    const std::int64_t end = offsets[1].as_int();
    check(begin >= 0 && begin <= end && static_cast<std::uint64_t>(end) <= data.size(),
          tensor + "lies outside the file");
    const auto bytes = static_cast<std::size_t>(end - begin);
    check(bytes == static_cast<std::size_t>(element_count(shape)) * dtype_size(*dtype),
          tensor + "has a size that does not match its shape");
    entries_.emplace(member.key, Entry{*dtype, std::move(shape),
                                       data.subspan(static_cast<std::size_t>(begin), bytes)});
  }
}

const SafetensorsFile::Entry& SafetensorsFile::entry(std::string_view name) const {
  const auto found = entries_.find(name);
  check(found != entries_.end(),
        "checkpoint has no tensor \"" + std::string(name) + "\" of a supported type");
  return found->second;
}

Tensor SafetensorsFile::load(std::string_view name) const {
  const Entry& source = entry(name);
  Tensor result = make_host_tensor(source.dtype, source.shape);
  if (!source.bytes.empty()) std::memcpy(result.raw(), source.bytes.data(), source.bytes.size());
  return result;
}

Tensor SafetensorsFile::load_f32(std::string_view name) const {
  const Entry& source = entry(name);
  Tensor result = make_host_tensor(DType::kF32, source.shape);
  const std::span<float> values = result.host<float>();
  if (source.dtype == DType::kF32) {
    if (!values.empty()) std::memcpy(values.data(), source.bytes.data(), source.bytes.size());
    return result;
  }
  check(source.dtype == DType::kF16 || source.dtype == DType::kBF16,
        "tensor \"" + std::string(name) + "\" is not floating point");
  const auto convert = source.dtype == DType::kF16 ? half_to_float : bfloat_to_float;
  for (std::size_t i = 0; i < values.size(); ++i) {
    std::uint16_t bits = 0;  // memcpy, because the file does not promise alignment.
    std::memcpy(&bits, source.bytes.data() + i * sizeof(bits), sizeof(bits));
    values[i] = convert(bits);
  }
  return result;
}

}  // namespace tensorforge
