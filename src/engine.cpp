#include "tensorforge/engine.h"

#include <algorithm>
#include <chrono>
#include <string>
#include <utility>

namespace tensorforge {
namespace {

double seconds_between(std::chrono::steady_clock::time_point from,
                       std::chrono::steady_clock::time_point to) {
  return std::chrono::duration<double>(to - from).count();
}

}  // namespace

Engine::Engine(const LlamaModel& model, const sched::LatencyModel& latency, EngineOptions options)
    : model_(model),
      latency_(latency),
      options_(std::move(options)),
      pool_(model.backend(), model.config(), options_.cache_blocks, options_.block_tokens) {
  check(options_.max_running > 0 && options_.max_queued > 0, "Engine: limits must be positive");
  check(!options_.policy.padding, "Engine: padded batches are not supported");
  const auto variants = model.backend().variants(Op::kLinear);
  for (const std::string& kernel : latency.kernels()) {
    check(std::find(variants.begin(), variants.end(), kernel) != variants.end(),
          "Engine: the backend has no linear kernel named " + kernel);
  }
}

std::optional<Engine::RequestId> Engine::submit(EngineRequest request) {
  check_request(model_.config(), request.options, request.prompt);
  const std::int64_t positions = max_cache_positions(
      model_.config(), request.options, static_cast<std::int64_t>(request.prompt.size()));
  check(pool_.blocks_for(positions) <= pool_.total_blocks(),
        "Engine: the request can never fit in the KV cache");
  const Sampler validate_sampling(request.options.sampling);

  const std::lock_guard lock(mutex_);
  if (static_cast<std::int64_t>(queue_.size()) >= options_.max_queued) return std::nullopt;
  const RequestId id = next_id_++;
  queue_.push_back({id, std::move(request), Clock::now()});
  return id;
}

void Engine::cancel(RequestId id) {
  const std::lock_guard lock(mutex_);
  cancelled_.push_back(id);
}

void Engine::apply_cancellations() {
  // Callbacks run after the lock is released, so that they can call submit() and cancel().
  std::vector<std::pair<EngineRequest, GenerationResult>> finished;
  std::vector<RequestId> ids;
  {
    const std::lock_guard lock(mutex_);
    ids.swap(cancelled_);
    for (RequestId id : ids) {
      const auto found = std::find_if(queue_.begin(), queue_.end(),
                                      [id](const Queued& queued) { return queued.id == id; });
      if (found == queue_.end()) continue;
      finished.emplace_back(std::move(found->request), GenerationResult{});
      queue_.erase(found);
    }
  }
  for (RequestId id : ids) {
    const auto found = std::find_if(running_.begin(), running_.end(),
                                    [id](const Running& running) { return running.id == id; });
    if (found == running_.end()) continue;
    finished.emplace_back(std::move(found->request), std::move(found->result));
    running_.erase(found);  // Returns its cache blocks.
  }
  for (auto& [request, result] : finished) {
    result.finish_reason = FinishReason::kCancelled;
    if (request.on_finish) request.on_finish(result);
  }
}

bool Engine::prepare_cache(SequenceCache& cache, std::span<const std::int32_t> prompt,
                           std::int64_t positions) {
  if (options_.prefix_cache) {
    // The last prompt token always runs, because its logits choose the first new token.
    cache.adopt(prefixes_.match(prompt.first(prompt.size() - 1)));
    // From here on the adopted blocks are in use, so eviction leaves them alone.
    const std::int64_t missing = pool_.blocks_for(positions) -
                                 static_cast<std::int64_t>(cache.blocks().size()) -
                                 pool_.free_blocks();
    // Evicting too little would lose prefixes and still not admit the request.
    if (missing > 0 && prefixes_.evictable_blocks() >= missing) prefixes_.evict(missing);
  }
  return cache.try_reserve(positions);
}

void Engine::remember(const Running& running) {
  if (!options_.prefix_cache) return;
  std::vector<std::int32_t> tokens = running.request.prompt;
  tokens.insert(tokens.end(), running.result.tokens.begin(), running.result.tokens.end());
  // The newest token has been sampled but is not in the cache.
  tokens.resize(static_cast<std::size_t>(running.cache.length()));
  prefixes_.insert(tokens, running.cache.blocks());
}

void Engine::admit() {
  const std::lock_guard lock(mutex_);
  while (!queue_.empty() && static_cast<std::int64_t>(running_.size()) < options_.max_running) {
    Queued& head = queue_.front();
    // Reserving the longest possible output means that a running request can never be stopped by a
    // full cache. The price is that memory for tokens that are never generated sits idle.
    SequenceCache cache(pool_);
    if (!prepare_cache(
            cache, head.request.prompt,
            max_cache_positions(model_.config(), head.request.options,
                                static_cast<std::int64_t>(head.request.prompt.size())))) {
      return;  // First come, first served: smaller requests do not overtake.
    }
    Sampler sampler(head.request.options.sampling);
    GenerationResult result;
    result.cached_prompt_tokens = cache.length();
    running_.push_back({.id = head.id,
                        .request = std::move(head.request),
                        .submitted = head.submitted,
                        .first_token = {},
                        .cache = std::move(cache),
                        .sampler = std::move(sampler),
                        .result = std::move(result)});
    queue_.pop_front();
  }
}

sched::QueueState Engine::queue_state() const {
  const Clock::time_point now = Clock::now();
  sched::QueueState state;
  state.iterations_without_prefill = iterations_without_prefill_;
  for (const Running& running : running_) {
    if (running.prompt_left() > 0) {
      state.prefill.push_back({running.id, running.prompt_left(), running.cache.length()});
      continue;
    }
    const auto generated = static_cast<double>(running.result.tokens.size());
    const double elapsed = seconds_between(running.first_token, now);
    state.decode.push_back(
        {running.id, running.cache.length(), options_.token_target * generated - elapsed});
  }
  return state;
}

bool Engine::accept_token(Running& running, std::int32_t token) {
  const GenerationOptions& options = running.request.options;
  GenerationResult& result = running.result;
  const Clock::time_point now = Clock::now();
  if (result.tokens.empty()) {
    running.first_token = now;
    result.time_to_first_token = now - running.submitted;
  } else {
    ++result.decode_steps;
    ++result.decoded_tokens;
  }
  result.decode_time = now - running.first_token;

  if (is_stop_token(model_.config(), options, token)) {
    result.finish_reason = FinishReason::kStopToken;
    return true;
  }
  result.tokens.push_back(token);
  running.next_token = token;
  if (running.request.on_token && !running.request.on_token(token)) {
    result.finish_reason = FinishReason::kCancelled;
    return true;
  }
  if (static_cast<std::int64_t>(result.tokens.size()) == options.max_new_tokens) {
    result.finish_reason = FinishReason::kMaxNewTokens;
    return true;
  }
  if (running.cache.length() == model_.config().max_positions) {
    result.finish_reason = FinishReason::kContextFull;
    return true;
  }
  return false;
}

bool Engine::step() {
  apply_cancellations();
  admit();
  if (running_.empty()) return false;

  const sched::QueueState state = queue_state();
  const sched::Plan plan = sched::plan_iteration(state, options_.policy, latency_, latency_);
  iterations_without_prefill_ =
      !state.prefill.empty() && plan.prefill.empty() ? iterations_without_prefill_ + 1 : 0;

  std::vector<SequenceInput> batch;
  std::vector<std::list<Running>::iterator> sampled;  // Requests that get a token, in batch order.
  auto chunk = plan.prefill.begin();
  for (auto running = running_.begin(); running != running_.end(); ++running) {
    if (running->prompt_left() == 0) {
      batch.push_back({{&running->next_token, 1}, &running->cache, Logits::kLastPosition});
      sampled.push_back(running);
    } else if (chunk != plan.prefill.end() && chunk->request == running->id) {
      const bool last = chunk->tokens == running->prompt_left();
      batch.push_back({std::span<const std::int32_t>(running->request.prompt)
                           .subspan(static_cast<std::size_t>(running->cache.length()),
                                    static_cast<std::size_t>(chunk->tokens)),
                       &running->cache, last ? Logits::kLastPosition : Logits::kNone});
      if (last) sampled.push_back(running);
      ++chunk;
    }
  }

  Backend& backend = model_.backend();
  backend.select_variant(Op::kLinear, latency_.kernels()[plan.kernel]);
  const Clock::time_point start = Clock::now();
  const Tensor logits = model_.forward(batch);
  const Tensor host = make_host_tensor(DType::kF32, logits.shape());
  backend.copy_to_host(logits, host);
  if (options_.on_iteration) {
    options_.on_iteration({plan, static_cast<std::int64_t>(state.decode.size()),
                           seconds_between(start, Clock::now())});
  }

  for (std::size_t i = 0; i < sampled.size(); ++i) {
    const auto running = sampled[i];
    // Now the prompt is complete, and requests admitted next can already share it.
    if (running->result.tokens.empty()) remember(*running);
    const Tensor row = host.slice(static_cast<std::int64_t>(i), 1);
    if (!accept_token(*running, running->sampler.sample(row.host<const float>()))) continue;
    remember(*running);
    // Give the memory back before the callback, which may be slow or submit more work.
    const EngineRequest request = std::move(running->request);
    const GenerationResult result = std::move(running->result);
    running_.erase(running);
    if (request.on_finish) request.on_finish(result);
  }
  return true;
}

void Engine::run_until_idle() {
  while (step()) {
  }
}

}  // namespace tensorforge
