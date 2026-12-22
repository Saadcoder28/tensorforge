#include <algorithm>
#include <iterator>
#include <limits>

#include "cuda/kernels.h"
#include "tensorforge/error.h"

namespace tensorforge::cuda {

std::vector<std::int32_t> attention_layout(const AttentionBatch& batch) {
  std::vector<std::int32_t> layout;
  std::vector<std::int32_t> blocks;
  for (const AttentionSequence& sequence : batch.sequences) {
    check(sequence.context <= std::numeric_limits<std::int32_t>::max(),
          "attention_layout: context is too long");
    const auto first_block = static_cast<std::int32_t>(blocks.size());
    for (std::int64_t t = sequence.rows; t-- > 0;) {
      layout.push_back(first_block);
      layout.push_back(static_cast<std::int32_t>(sequence.context - t));
    }
    const std::int64_t used = (sequence.context - 1) / batch.block_tokens + 1;
    std::copy_n(sequence.blocks.begin(), used, std::back_inserter(blocks));
  }
  layout.insert(layout.end(), blocks.begin(), blocks.end());
  return layout;
}

}  // namespace tensorforge::cuda
