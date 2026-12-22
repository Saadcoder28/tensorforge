#pragma once

#include <cstdint>
#include <vector>

#include "tensorforge/sched/latency_model.h"

namespace tensorforge::sched {

using RequestId = std::int64_t;

struct PrefillWork {
  RequestId request;
  std::int64_t remaining;  // Prompt tokens not processed yet. Positive.
  std::int64_t cached;     // Prompt tokens already in the KV cache.
};

struct DecodeWork {
  RequestId request;
  std::int64_t cached;  // Tokens in the KV cache.
  double slack;         // Seconds until the next token is due. Negative if it is already late.
};

// Everything a scheduling decision may depend on. Holding only admitted requests keeps memory
// admission separate from batch planning.
struct QueueState {
  std::vector<PrefillWork> prefill;  // In service order.
  std::vector<DecodeWork> decode;
  std::int64_t iterations_without_prefill = 0;  // Consecutive, while prefill work was waiting.
};

enum class ChunkRule : std::uint8_t {
  kFixedBudget,  // Up to `token_budget` rows per iteration, however long that takes.
  kDeadline,     // As many rows as the model predicts will finish before the tightest deadline.
};
enum class KernelRule : std::uint8_t {
  kFirst,    // Always kernel 0. For ablation.
  kFastest,  // Size the chunk first, then take the fastest kernel for it.
  kJoint,    // Search chunk sizes and kernels together.
};

struct Policy {
  ChunkRule chunk = ChunkRule::kDeadline;
  KernelRule kernel = KernelRule::kJoint;
  // Allow a batch to be padded to a larger measured row count when that is predicted to be faster.
  bool padding = true;
  std::int64_t token_budget = 512;  // kFixedBudget only.
  std::int64_t max_rows = 2048;     // Upper limit for every rule.
  // Rows are rounded down to a multiple of this when prompt tokens allow. 1 turns it off.
  std::int64_t alignment = 1;
  // Under kDeadline, prefill work that waited this long gets one smallest step regardless of
  // deadlines, so that overload cannot starve it.
  std::int64_t starvation_limit = 16;
};

struct PrefillChunk {
  RequestId request;
  std::int64_t tokens;
};

struct Plan {
  std::vector<PrefillChunk> prefill;  // Every decoding request also gets one row.
  std::size_t kernel = 0;             // Index into the kernel model's kernels().
  Load load;                          // The useful work.
  std::int64_t padded_rows = 0;       // Rows the kernel runs, at least load.rows.
  double predicted_seconds = 0;

  bool empty() const { return load.rows == 0; }
};

// Chooses the next iteration. A pure function: the same arguments always give the same plan, and
// nothing is read from a clock or a device. All decoding requests always run. `chunk_model` sizes
// the chunk and `kernel_model` picks the kernel; kJoint uses `kernel_model` for both.
Plan plan_iteration(const QueueState& state, const Policy& policy, const LatencyModel& chunk_model,
                    const LatencyModel& kernel_model);

}  // namespace tensorforge::sched
