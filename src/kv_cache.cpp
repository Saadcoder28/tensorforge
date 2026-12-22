#include "tensorforge/kv_cache.h"

#include <iterator>
#include <limits>
#include <utility>

namespace tensorforge {

KvBlockPool::KvBlockPool(Backend& backend, const ModelConfig& config, std::int64_t blocks,
                         std::int64_t block_tokens)
    : total_blocks_(blocks), block_tokens_(block_tokens) {
  check(blocks > 0 && block_tokens > 0, "KvBlockPool: sizes must be positive");
  check(blocks <= std::numeric_limits<std::int32_t>::max() / block_tokens,
        "KvBlockPool: rows must fit in 32 bits");
  const Shape shape = {blocks * block_tokens, config.kv_heads, config.head_dim};
  for (std::int64_t layer = 0; layer < config.layers; ++layer) {
    layers_.push_back({backend.allocate(DType::kF32, shape), backend.allocate(DType::kF32, shape)});
  }
  // The full capacity is set aside here, so returning a block never allocates and cannot throw.
  references_.resize(static_cast<std::size_t>(blocks));
  free_.reserve(static_cast<std::size_t>(blocks));
  for (std::int64_t block = blocks; block-- > 0;) free_.push_back(static_cast<std::int32_t>(block));
}

std::int64_t KvBlockPool::blocks_for(std::int64_t tokens) const {
  return tokens / block_tokens_ + (tokens % block_tokens_ != 0 ? 1 : 0);
}

std::size_t KvBlockPool::bytes() const {
  std::size_t total = 0;
  for (const Layer& layer : layers_) total += layer.keys.bytes() + layer.values.bytes();
  return total;
}

std::int32_t KvBlockPool::references(std::int32_t block) const {
  return references_.at(static_cast<std::size_t>(block));
}

void KvBlockPool::retain(std::int32_t block) {
  check(references(block) > 0, "KvBlockPool: cannot share a free block");
  ++references_[static_cast<std::size_t>(block)];
}

void KvBlockPool::release(std::int32_t block) noexcept {
  if (--references_[static_cast<std::size_t>(block)] == 0) free_.push_back(block);
}

const Tensor& KvBlockPool::keys(std::int64_t layer) const {
  return layers_.at(static_cast<std::size_t>(layer)).keys;
}

const Tensor& KvBlockPool::values(std::int64_t layer) const {
  return layers_.at(static_cast<std::size_t>(layer)).values;
}

SequenceCache::SequenceCache(SequenceCache&& other) noexcept
    : pool_(other.pool_),
      blocks_(std::exchange(other.blocks_, {})),
      length_(std::exchange(other.length_, 0)) {}

SequenceCache& SequenceCache::operator=(SequenceCache&& other) noexcept {
  if (this != &other) {
    release_from(0);
    pool_ = other.pool_;
    blocks_ = std::exchange(other.blocks_, {});
    length_ = std::exchange(other.length_, 0);
  }
  return *this;
}

std::int64_t SequenceCache::capacity() const {
  return static_cast<std::int64_t>(blocks_.size()) * pool_->block_tokens();
}

void SequenceCache::adopt(std::span<const std::int32_t> blocks) {
  check(blocks_.empty(), "SequenceCache: only an empty cache can adopt blocks");
  blocks_.reserve(blocks.size());
  for (std::int32_t block : blocks) {
    pool_->retain(block);
    blocks_.push_back(block);
  }
  length_ = capacity();
}

bool SequenceCache::try_reserve(std::int64_t tokens) {
  const std::int64_t missing =
      pool_->blocks_for(tokens) - static_cast<std::int64_t>(blocks_.size());
  if (missing <= 0) return true;
  if (missing > pool_->free_blocks()) return false;
  const auto taken = pool_->free_.end() - missing;
  blocks_.insert(blocks_.end(), std::make_reverse_iterator(pool_->free_.end()),
                 std::make_reverse_iterator(taken));
  for (auto block = taken; block != pool_->free_.end(); ++block) {
    pool_->references_[static_cast<std::size_t>(*block)] = 1;
  }
  pool_->free_.erase(taken, pool_->free_.end());
  return true;
}

std::int32_t SequenceCache::row(std::int64_t position) const {
  check(position >= 0 && position < capacity(), "SequenceCache: position has no block");
  const std::int64_t size = pool_->block_tokens();
  const std::int64_t block = blocks_[static_cast<std::size_t>(position / size)];
  return static_cast<std::int32_t>(block * size + position % size);
}

void SequenceCache::advance(std::int64_t positions) {
  check(positions >= 0 && positions <= capacity() - length_, "SequenceCache: out of capacity");
  length_ += positions;
}

void SequenceCache::truncate(std::int64_t length) {
  check(length >= 0 && length <= length_, "SequenceCache: cannot truncate to a longer length");
  if (length < length_ && length % pool_->block_tokens() != 0) {
    const auto last = static_cast<std::size_t>(length / pool_->block_tokens());
    check(pool_->references(blocks_[last]) == 1, "SequenceCache: cannot truncate a shared block");
  }
  length_ = length;
  release_from(static_cast<std::size_t>(pool_->blocks_for(length)));
}

void SequenceCache::release_from(std::size_t first_block) noexcept {
  while (blocks_.size() > first_block) {
    pool_->release(blocks_.back());
    blocks_.pop_back();
  }
}

}  // namespace tensorforge
