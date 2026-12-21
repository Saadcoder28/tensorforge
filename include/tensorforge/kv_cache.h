#pragma once

#include <cstdint>
#include <vector>

#include "tensorforge/backend.h"
#include "tensorforge/model_config.h"

namespace tensorforge {

// Keys and values of the positions one sequence has already processed.
//
// Each layer holds two [capacity, kv_heads, head_dim] tensors. With the position as the outermost
// dimension, new rows are appended in place and a run of positions is one contiguous block, which
// is what a paged cache will need.
class KvCache {
 public:
  KvCache(Backend& backend, const ModelConfig& config, std::int64_t capacity);

  std::int64_t length() const { return length_; }
  std::int64_t capacity() const { return capacity_; }
  std::size_t bytes() const;

  // The first `positions` rows of a layer. Rows past length() are not valid until advance().
  Tensor keys(std::int64_t layer, std::int64_t positions) const;
  Tensor values(std::int64_t layer, std::int64_t positions) const;

  // Commits rows that every layer has written. A forward pass that throws never gets here, so the
  // cache still describes the positions from before it.
  void advance(std::int64_t positions);
  // Forgets every position from `length` on, for example after rejected speculative tokens.
  void truncate(std::int64_t length);

 private:
  struct Layer {
    Tensor keys;
    Tensor values;
  };
  std::vector<Layer> layers_;
  std::int64_t capacity_;
  std::int64_t length_ = 0;
};

}  // namespace tensorforge
