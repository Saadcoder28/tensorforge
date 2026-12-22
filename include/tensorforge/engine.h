#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <mutex>
#include <optional>
#include <vector>

#include "tensorforge/generator.h"
#include "tensorforge/kv_cache.h"
#include "tensorforge/llama.h"
#include "tensorforge/prefix_cache.h"
#include "tensorforge/sched/planner.h"

namespace tensorforge {

struct EngineRequest {
  std::vector<std::int32_t> prompt;
  GenerationOptions options = {};  // prefill_chunk is ignored, because the planner decides.
  // Both callbacks run on the thread that calls step(). They may call submit() and cancel(), and
  // must not throw.
  TokenCallback on_token = {};
  std::function<void(const GenerationResult&)> on_finish = {};
};

// What one iteration was predicted to take and what it took.
struct IterationRecord {
  sched::Plan plan;
  std::int64_t decodes = 0;
  double seconds = 0;
};

struct EngineOptions {
  std::int64_t cache_blocks = 64;
  std::int64_t block_tokens = 32;
  std::int64_t max_running = 32;
  std::int64_t max_queued = 256;  // submit() refuses more. This is the engine's backpressure.
  // Keeps finished prompts and answers in cache memory that is not needed otherwise, and reuses
  // them for requests that start with the same tokens. The time to first token then shows whether
  // someone else recently used a prefix, so turn it off if users must not learn that.
  bool prefix_cache = true;
  double token_target = 0.05;  // Seconds per token that deadline policies aim for.
  sched::Policy policy = {.chunk = sched::ChunkRule::kFixedBudget,
                          .kernel = sched::KernelRule::kFastest,
                          .padding = false,
                          .token_budget = 256};
  std::function<void(const IterationRecord&)> on_iteration = {};
};

// Continuous batching: requests join and leave the running batch between iterations, so a short
// request never waits for a long one to finish. Every iteration runs what the planner chose.
//
// submit() and cancel() are safe from any thread. step() must be called by one thread at a time.
class Engine {
 public:
  using RequestId = sched::RequestId;

  // `latency` must outlive the engine. Its kernels must be variants of the backend's linear op,
  // which is the operation that dominates run time.
  Engine(const LlamaModel& model, const sched::LatencyModel& latency, EngineOptions options);

  // Returns nothing if the queue is full. Throws if the request could never run.
  std::optional<RequestId> submit(EngineRequest request);
  // The request finishes with FinishReason::kCancelled at the start of the next step(). Unknown and
  // finished ids are ignored.
  void cancel(RequestId id);

  // Runs one iteration. Returns false if there was nothing to do.
  bool step();
  void run_until_idle();

  const KvBlockPool& pool() const { return pool_; }
  const PrefixCache& prefix_cache() const { return prefixes_; }

 private:
  using Clock = std::chrono::steady_clock;

  struct Queued {
    RequestId id;
    EngineRequest request;
    Clock::time_point submitted;
  };
  struct Running {
    RequestId id;
    EngineRequest request;
    Clock::time_point submitted;
    Clock::time_point first_token;
    SequenceCache cache;
    Sampler sampler;
    GenerationResult result;
    std::int32_t next_token = 0;  // Sampled but not yet fed back.

    std::int64_t prompt_left() const {
      const auto prompt = static_cast<std::int64_t>(request.prompt.size());
      return std::max<std::int64_t>(0, prompt - cache.length());  // Decoding goes past the prompt.
    }
  };

  void apply_cancellations();
  void admit();
  // Gives `cache` the known prefix of the prompt and room for `positions`, evicting old prefixes if
  // needed. Returns false if there is not enough memory now.
  bool prepare_cache(SequenceCache& cache, std::span<const std::int32_t> prompt,
                     std::int64_t positions);
  // Makes the full blocks of a sequence available to later requests.
  void remember(const Running& running);
  sched::QueueState queue_state() const;
  // Handles a sampled token. Returns true if the request is finished.
  bool accept_token(Running& running, std::int32_t token);

  const LlamaModel& model_;
  const sched::LatencyModel& latency_;
  EngineOptions options_;
  KvBlockPool pool_;
  PrefixCache prefixes_{pool_};
  std::list<Running> running_;  // In admission order.
  std::int64_t iterations_without_prefill_ = 0;

  std::mutex mutex_;  // Guards everything below.
  std::deque<Queued> queue_;
  std::vector<RequestId> cancelled_;
  RequestId next_id_ = 0;
};

}  // namespace tensorforge
