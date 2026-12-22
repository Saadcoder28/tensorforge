#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "tensorforge/backend.h"
#include "tensorforge/model_config.h"
#include "tensorforge/sched/linear_profile.h"

// Measures how long one layer's attention takes with each kernel.
namespace tensorforge::sched {

// A batch of equal sequences. Decoding has many sequences with one row, a prompt has one sequence
// with many rows.
struct AttentionLoad {
  std::int64_t sequences = 0;
  std::int64_t rows = 0;     // Query rows of each sequence.
  std::int64_t context = 0;  // Cached tokens of each sequence, including the query rows.
  bool operator==(const AttentionLoad&) const = default;
};

struct AttentionTiming {
  std::string kernel;
  AttentionLoad load;
  double median = 0;  // Seconds per call.
  double p10 = 0;
  double p90 = 0;
};

// Decoding batches of 1 to 64 sequences and prompt chunks of 2 to 512 rows, each with contexts of
// 128 to 4096 tokens. The small prompt chunks show where the kernels change places.
std::vector<AttentionLoad> attention_loads();

// Times every kernel on every load, in rounds as measure_linear does. Cache blocks hold 32 tokens
// and are in random order, as after hours of serving. Selects the default variant when done.
std::vector<AttentionTiming> measure_attention(Backend& backend, const ModelConfig& config,
                                               std::span<const AttentionLoad> loads,
                                               const MeasureOptions& options = {});

// Text form, one timing per line.
std::string to_csv(std::span<const AttentionTiming> timings);

}  // namespace tensorforge::sched
