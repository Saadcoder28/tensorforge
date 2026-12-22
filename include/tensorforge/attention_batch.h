#pragma once

#include <cstdint>
#include <span>

namespace tensorforge {

// Where one sequence of a batch finds its keys and values. Position p is stored in cache row
// blocks[p / block_tokens] * block_tokens + p % block_tokens.
struct AttentionSequence {
  std::int64_t rows;     // Query rows, which are the last `rows` positions of the context.
  std::int64_t context;  // Positions 0..context-1 are cached, including the query rows.
  std::span<const std::int32_t> blocks;
};

// The query rows of the sequences follow each other in the query tensor.
struct AttentionBatch {
  std::span<const AttentionSequence> sequences;
  std::int64_t block_tokens;
};

}  // namespace tensorforge
