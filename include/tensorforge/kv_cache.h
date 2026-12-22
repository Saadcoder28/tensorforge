#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "tensorforge/backend.h"
#include "tensorforge/model_config.h"

namespace tensorforge {

// All key/value memory of an engine, cut into blocks of `block_tokens` positions. A block covers
// those positions in every layer. Fixed-size blocks cannot fragment the pool: any free block fits
// any sequence, and a sequence wastes less than one block.
//
// Blocks are reference counted, because sequences that start with the same tokens can share them. A
// block returns to the free list when its last reference is released.
//
// Not thread-safe. The pool must outlive its sequences.
class KvBlockPool {
 public:
  KvBlockPool(Backend& backend, const ModelConfig& config, std::int64_t blocks,
              std::int64_t block_tokens);
  KvBlockPool(const KvBlockPool&) = delete;
  KvBlockPool& operator=(const KvBlockPool&) = delete;

  std::int64_t block_tokens() const { return block_tokens_; }
  std::int64_t total_blocks() const { return total_blocks_; }
  std::int64_t free_blocks() const { return static_cast<std::int64_t>(free_.size()); }
  std::int64_t blocks_for(std::int64_t tokens) const;
  std::size_t bytes() const;

  std::int32_t references(std::int32_t block) const;
  // Adds a reference to a block that has at least one.
  void retain(std::int32_t block);
  void release(std::int32_t block) noexcept;

  // [total_blocks * block_tokens, kv_heads, head_dim]
  const Tensor& keys(std::int64_t layer) const;
  const Tensor& values(std::int64_t layer) const;

 private:
  friend class SequenceCache;
  struct Layer {
    Tensor keys;
    Tensor values;
  };

  std::vector<Layer> layers_;
  std::vector<std::int32_t> free_;  // A stack, so that recently used blocks are reused first.
  std::vector<std::int32_t> references_;
  std::int64_t total_blocks_;
  std::int64_t block_tokens_;
};

// The cached positions of one sequence. Holds a reference to each of its blocks until destroyed.
class SequenceCache {
 public:
  explicit SequenceCache(KvBlockPool& pool) : pool_(&pool) {}
  ~SequenceCache() { release_from(0); }
  SequenceCache(SequenceCache&& other) noexcept;
  SequenceCache& operator=(SequenceCache&& other) noexcept;

  const KvBlockPool& pool() const { return *pool_; }
  std::int64_t length() const { return length_; }
  // Positions that fit in the blocks held now.
  std::int64_t capacity() const;
  std::span<const std::int32_t> blocks() const { return blocks_; }

  // Starts an empty cache with full blocks that another sequence has written, and shares them.
  // Their positions count as cached.
  void adopt(std::span<const std::int32_t> blocks);
  // Makes room for `tokens` positions in total. Takes nothing and returns false if the pool has too
  // few free blocks.
  bool try_reserve(std::int64_t tokens);
  // The row of the pool's tensors that holds `position`, which must be within capacity().
  std::int32_t row(std::int64_t position) const;

  // Commits rows that every layer has written. A forward pass that throws never gets here, so the
  // cache still describes the positions from before it.
  void advance(std::int64_t positions);
  // Forgets every position from `length` on, for example after rejected speculative tokens, and
  // returns the blocks that are no longer needed. Throws if the sequence would go on writing in a
  // block that it shares.
  void truncate(std::int64_t length);

 private:
  void release_from(std::size_t first_block) noexcept;

  KvBlockPool* pool_;
  std::vector<std::int32_t> blocks_;
  std::int64_t length_ = 0;
};

}  // namespace tensorforge
