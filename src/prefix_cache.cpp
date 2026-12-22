#include "tensorforge/prefix_cache.h"

#include <algorithm>

namespace tensorforge {
namespace {

std::vector<std::int32_t> block_key(std::span<const std::int32_t> tokens, std::size_t block,
                                    std::size_t block_tokens) {
  const auto part = tokens.subspan(block * block_tokens, block_tokens);
  return {part.begin(), part.end()};
}

}  // namespace

PrefixCache::~PrefixCache() { release_all(root_); }

void PrefixCache::release_all(Node& node) noexcept {
  for (auto& [tokens, child] : node.children) {
    release_all(*child);
    pool_->release(child->block);
  }
}

void PrefixCache::touch(Node& node) {
  if (node.children.empty()) {
    leaves_.erase({node.last_used, &node});
    leaves_.insert({clock_, &node});
  }
  node.last_used = clock_;
}

std::vector<std::int32_t> PrefixCache::match(std::span<const std::int32_t> tokens) {
  const auto size = static_cast<std::size_t>(pool_->block_tokens());
  ++clock_;
  std::vector<std::int32_t> blocks;
  Node* node = &root_;
  for (std::size_t i = 0; i < tokens.size() / size; ++i) {
    const auto child = node->children.find(block_key(tokens, i, size));
    if (child == node->children.end()) break;
    node = child->second.get();
    touch(*node);
    blocks.push_back(node->block);
  }
  return blocks;
}

void PrefixCache::insert(std::span<const std::int32_t> tokens,
                         std::span<const std::int32_t> blocks) {
  const auto size = static_cast<std::size_t>(pool_->block_tokens());
  check(blocks.size() >= tokens.size() / size, "PrefixCache: fewer blocks than tokens");
  ++clock_;
  Node* node = &root_;
  for (std::size_t i = 0; i < tokens.size() / size; ++i) {
    auto key = block_key(tokens, i, size);
    auto child = node->children.find(key);
    if (child == node->children.end()) {
      auto added = std::make_unique<Node>();
      added->parent = node;
      added->block = blocks[i];
      leaves_.erase({node->last_used, node});  // It is about to have a child.
      child = node->children.emplace(std::move(key), std::move(added)).first;
      pool_->retain(blocks[i]);
      ++blocks_;
    }
    node = child->second.get();
    touch(*node);
  }
}

std::int64_t PrefixCache::evict(std::int64_t count) {
  std::int64_t returned = 0;
  while (returned < count) {
    const auto oldest = std::find_if(leaves_.begin(), leaves_.end(), [&](const Age& leaf) {
      return pool_->references(leaf.second->block) == 1;
    });
    if (oldest == leaves_.end()) break;
    Node* const node = oldest->second;
    Node* const parent = node->parent;
    leaves_.erase(oldest);
    pool_->release(node->block);
    --blocks_;
    ++returned;
    std::erase_if(parent->children, [&](const auto& entry) { return entry.second.get() == node; });
    if (parent != &root_ && parent->children.empty()) leaves_.insert({parent->last_used, parent});
  }
  return returned;
}

// A sequence that uses a block also uses every block before it. An unused node therefore has only
// unused descendants, and all of them can go.
std::int64_t PrefixCache::evictable_blocks() const { return count_unused(root_); }

std::int64_t PrefixCache::count_unused(const Node& node) const {
  std::int64_t count = 0;
  for (const auto& [tokens, child] : node.children) {
    count += count_unused(*child) + (pool_->references(child->block) == 1 ? 1 : 0);
  }
  return count;
}

}  // namespace tensorforge
