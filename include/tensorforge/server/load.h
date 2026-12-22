#pragma once

#include <cstdint>
#include <span>
#include <string>

#include "tensorforge/sched/simulator.h"

namespace tensorforge::server {

struct LoadOptions {
  std::string address = "127.0.0.1";  // IPv4
  std::uint16_t port = 8080;
  double first_token_target = 1.0;  // Seconds from arrival to the first text.
  double token_target = 0.05;       // Mean seconds per token after the first.
  // Prompts are random token ids in [first_token_id, last_token_id]. The first `shared_tokens` of
  // each prompt are the same for all requests.
  std::int32_t first_token_id = 100;
  std::int32_t last_token_id = 511;
  std::int64_t shared_tokens = 0;
  std::uint64_t seed = 0;
  double timeout = 120;  // Seconds without any data, after which a request counts as failed.
};

struct LoadResult {
  std::int64_t completed = 0;
  std::int64_t rejected = 0;     // Status 503.
  std::int64_t failed = 0;       // Everything else that went wrong.
  std::int64_t met_targets = 0;  // Completed requests that met both latency targets.
  double duration = 0;           // From the start until the last request ended.
  double goodput = 0;            // met_targets / duration
  double output_tokens_per_second = 0;
  sched::Percentiles first_token;
  sched::Percentiles time_per_token;  // One mean per request, over the tokens after the first.
};

// Sends the workload to a server as streaming completions and measures what clients see. The loop
// is open: a request is sent when it is due, whether or not earlier ones have been answered, and
// its latency counts from that moment.
LoadResult run_load(std::span<const sched::SimulatedRequest> workload, const LoadOptions& options);

}  // namespace tensorforge::server
