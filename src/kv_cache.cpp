#include "tensorforge/kv_cache.h"

namespace tensorforge {

KvCache::KvCache(Backend& backend, const ModelConfig& config, std::int64_t capacity)
    : capacity_(capacity) {
  check(capacity > 0, "KvCache: capacity must be positive");
  const Shape shape = {capacity, config.kv_heads, config.head_dim};
  for (std::int64_t layer = 0; layer < config.layers; ++layer) {
    layers_.push_back({backend.allocate(DType::kF32, shape), backend.allocate(DType::kF32, shape)});
  }
}

std::size_t KvCache::bytes() const {
  std::size_t total = 0;
  for (const Layer& layer : layers_) total += layer.keys.bytes() + layer.values.bytes();
  return total;
}

Tensor KvCache::keys(std::int64_t layer, std::int64_t positions) const {
  return layers_.at(static_cast<std::size_t>(layer)).keys.slice(0, positions);
}

Tensor KvCache::values(std::int64_t layer, std::int64_t positions) const {
  return layers_.at(static_cast<std::size_t>(layer)).values.slice(0, positions);
}

void KvCache::advance(std::int64_t positions) {
  check(positions >= 0 && positions <= capacity_ - length_, "KvCache: out of capacity");
  length_ += positions;
}

void KvCache::truncate(std::int64_t length) {
  check(length >= 0 && length <= length_, "KvCache: cannot truncate to a longer length");
  length_ = length;
}

}  // namespace tensorforge
