#include <algorithm>
#include <iterator>
#include <limits>

#include "cuda/kernels.h"
#include "tensorforge/error.h"

namespace tensorforge::cuda {
namespace {

constexpr std::int64_t kTileRows = 32;          // Like kAttentionTile in the kernel.
constexpr std::int64_t kMaxTiledHeadDim = 128;  // Longer tiles do not fit in shared memory.

// A tile costs about the same however many rows it has, so a few rows are better off alone. The
// limit is a guess until both kernels have been measured on a GPU.
constexpr std::int64_t kFewestTiledRows = 8;

}  // namespace

AttentionLayout attention_layout(AttentionKernel kernel, const AttentionBatch& batch,
                                 std::int64_t head_dim) {
  std::int64_t fewest = kFewestTiledRows;
  if (kernel == AttentionKernel::kTiled) fewest = 1;
  if (kernel == AttentionKernel::kOnline || head_dim > kMaxTiledHeadDim) fewest = kTileRows + 1;

  AttentionLayout layout;
  std::vector<std::int32_t> online;
  std::vector<std::int32_t> blocks;
  std::int64_t first_row = 0;
  const auto add = [&](std::vector<std::int32_t>& tiles, std::int64_t row, std::int64_t rows,
                       std::int64_t visible) {
    for (std::int64_t value : {row, rows, static_cast<std::int64_t>(blocks.size()), visible}) {
      check(value <= std::numeric_limits<std::int32_t>::max(),
            "attention_layout: the batch is too large");
      tiles.push_back(static_cast<std::int32_t>(value));
    }
  };
  for (const AttentionSequence& sequence : batch.sequences) {
    for (std::int64_t begin = 0; begin < sequence.rows; begin += kTileRows) {
      const std::int64_t rows = std::min(kTileRows, sequence.rows - begin);
      const std::int64_t visible = sequence.context - sequence.rows + begin + 1;
      if (rows >= fewest) {
        add(layout.data, first_row + begin, rows, visible);
        ++layout.tiled;
        continue;
      }
      for (std::int64_t i = 0; i < rows; ++i) add(online, first_row + begin + i, 1, visible + i);
      layout.online += static_cast<int>(rows);
    }
    first_row += sequence.rows;
    const std::int64_t used = (sequence.context - 1) / batch.block_tokens + 1;
    std::copy_n(sequence.blocks.begin(), used, std::back_inserter(blocks));
  }
  layout.data.insert(layout.data.end(), online.begin(), online.end());
  layout.data.insert(layout.data.end(), blocks.begin(), blocks.end());
  return layout;
}

}  // namespace tensorforge::cuda
