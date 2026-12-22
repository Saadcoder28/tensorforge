#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <utility>
#include <vector>

#include "tensorforge/kv_cache.h"

namespace tensorforge {

// Remembers the cache blocks of earlier sequences, so that a new sequence that starts with the same
// tokens can use them instead of computing them again.
//
// Blocks form a tree. A node is one full block, reached by the tokens it holds, and the path from
// the root spells out everything before it. That matters because keys and values depend on all
// earlier tokens. Tokens are compared, not hashes, so a collision can never serve wrong state.
//
// Full blocks are never written again, which is what makes sharing them safe. The tree holds a
// reference to each of its blocks. Blocks that nobody else references are given back, least
// recently used first, when evict() is called.
//
// Not thread-safe. The pool must outlive the cache.
class PrefixCache {
 public:
  explicit PrefixCache(KvBlockPool& pool) : pool_(&pool) {}
  ~PrefixCache();
  PrefixCache(const PrefixCache&) = delete;
  PrefixCache& operator=(const PrefixCache&) = delete;

  // Blocks of the longest known prefix of `tokens`, in order. They stay valid until the next call
  // to evict(), so a sequence that wants them must adopt() them before that.
  std::vector<std::int32_t> match(std::span<const std::int32_t> tokens);

  // Remembers the full blocks of a sequence that has cached `tokens` in `blocks`. Where the same
  // tokens are known already, the known block stays.
  void insert(std::span<const std::int32_t> tokens, std::span<const std::int32_t> blocks);

  // Forgets blocks that no sequence uses until `count` were returned to the pool or none are left.
  // Returns how many were returned.
  std::int64_t evict(std::int64_t count);

  std::int64_t blocks() const { return blocks_; }
  // Blocks that evict() could return now.
  std::int64_t evictable_blocks() const;

 private:
  struct Node {
    Node* parent = nullptr;
    std::int32_t block = -1;
    std::uint64_t last_used = 0;
    std::map<std::vector<std::int32_t>, std::unique_ptr<Node>> children = {};
  };
  using Age = std::pair<std::uint64_t, Node*>;

  void touch(Node& node);
  std::int64_t count_unused(const Node& node) const;
  void release_all(Node& node) noexcept;

  KvBlockPool* pool_;
  Node root_;
  std::set<Age> leaves_;  // Only leaves can be evicted: a child is useless without its parent.
  std::uint64_t clock_ = 0;
  std::int64_t blocks_ = 0;
};

}  // namespace tensorforge
