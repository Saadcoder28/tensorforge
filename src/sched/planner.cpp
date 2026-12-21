#include "tensorforge/sched/planner.h"

#include <algorithm>
#include <limits>

#include "tensorforge/error.h"

namespace tensorforge::sched {
namespace {

struct Choice {
  std::size_t kernel = 0;
  std::int64_t padded_rows = 0;
  double seconds = std::numeric_limits<double>::infinity();
};

class Planner {
 public:
  Planner(const QueueState& state, const Policy& policy, const LatencyModel& chunk_model,
          const LatencyModel& kernel_model)
      : state_(state),
        policy_(policy),
        chunk_model_(policy.kernel == KernelRule::kJoint ? kernel_model : chunk_model),
        kernel_model_(kernel_model),
        decode_rows_(static_cast<std::int64_t>(state.decode.size())) {
    for (const DecodeWork& work : state.decode) decode_context_ += work.cached + 1;
    for (const PrefillWork& work : state.prefill) {
      check(work.remaining > 0 && work.cached >= 0, "plan_iteration: invalid prefill work");
      prefill_tokens_ += work.remaining;
    }
  }

  Plan run() const {
    // Decodes are never dropped, so more of them than max_rows is allowed and leaves no prefill.
    const std::int64_t room = std::max<std::int64_t>(0, policy_.max_rows - decode_rows_);
    const std::int64_t largest = decode_rows_ + std::min(prefill_tokens_, room);
    if (largest == 0) return {};
    const std::int64_t rows =
        policy_.chunk == ChunkRule::kFixedBudget ? budget_rows(largest) : deadline_rows(largest);
    Plan plan;
    plan.load = load_for(rows, &plan.prefill);
    const Choice choice = choose_kernel(kernel_model_, plan.load);
    plan.kernel = choice.kernel;
    plan.padded_rows = choice.padded_rows;
    plan.predicted_seconds = choice.seconds;
    return plan;
  }

 private:
  // The load of an iteration of `rows` rows, filling prompts in service order.
  Load load_for(std::int64_t rows, std::vector<PrefillChunk>* chunks = nullptr) const {
    Load load{rows, decode_context_};
    std::int64_t left = rows - decode_rows_;
    for (const PrefillWork& work : state_.prefill) {
      if (left <= 0) break;
      const std::int64_t tokens = std::min(left, work.remaining);
      load.context += work.cached + tokens;
      left -= tokens;
      if (chunks != nullptr) chunks->push_back({work.request, tokens});
    }
    return load;
  }

  std::int64_t align(std::int64_t rows) const {
    const std::int64_t aligned = rows / policy_.alignment * policy_.alignment;
    return aligned > decode_rows_ ? aligned : rows;
  }

  std::int64_t budget_rows(std::int64_t largest) const {
    // A batch that holds all waiting prompt tokens has nothing to gain from being cut shorter.
    const std::int64_t rows = std::clamp(policy_.token_budget, decode_rows_, largest);
    return rows == decode_rows_ + prefill_tokens_ ? rows : align(rows);
  }

  std::int64_t deadline_rows(std::int64_t largest) const {
    if (state_.decode.empty()) return largest;  // Nobody is waiting for a next token.
    if (largest == decode_rows_) return decode_rows_;
    double deadline = std::numeric_limits<double>::infinity();
    for (const DecodeWork& work : state_.decode) deadline = std::min(deadline, work.slack);

    // Scan from the largest batch down. A stepped profile is not monotonic, so a smaller batch
    // that misses the deadline says nothing about larger ones, and binary search would be wrong.
    if (choose_kernel(chunk_model_, load_for(largest)).seconds <= deadline) return largest;
    const auto candidates = chunk_model_.candidate_rows();
    std::int64_t smallest = largest;
    for (std::size_t i = candidates.size(); i-- > 0;) {
      const std::int64_t rows = candidates[i];
      if (rows >= largest) continue;
      if (rows <= decode_rows_) break;
      if (choose_kernel(chunk_model_, load_for(rows)).seconds <= deadline) return align(rows);
      smallest = rows;
    }
    const bool starving = state_.iterations_without_prefill >= policy_.starvation_limit;
    return starving ? smallest : decode_rows_;
  }

  Choice choose_kernel(const LatencyModel& model, const Load& load) const {
    if (policy_.kernel == KernelRule::kFirst) return {0, load.rows, model.seconds(0, load)};
    const std::size_t fastest = model.fastest_kernel(load);
    Choice best{fastest, load.rows, model.seconds(fastest, load)};
    if (policy_.kernel != KernelRule::kJoint || !policy_.padding) return best;
    const auto candidates = model.candidate_rows();
    auto rows = std::upper_bound(candidates.begin(), candidates.end(), load.rows);
    // Padding far beyond the batch cannot pay off, so look only at the next few shapes.
    constexpr int kPaddingSteps = 4;
    for (int step = 0; step < kPaddingSteps && rows != candidates.end(); ++step, ++rows) {
      const Load padded{*rows, load.context};
      const std::size_t kernel = model.fastest_kernel(padded);
      const double seconds = model.seconds(kernel, padded);
      if (seconds < best.seconds) best = {kernel, *rows, seconds};
    }
    return best;
  }

  const QueueState& state_;
  const Policy& policy_;
  const LatencyModel& chunk_model_;
  const LatencyModel& kernel_model_;
  std::int64_t decode_rows_;
  std::int64_t decode_context_ = 0;
  std::int64_t prefill_tokens_ = 0;
};

}  // namespace

Plan plan_iteration(const QueueState& state, const Policy& policy, const LatencyModel& chunk_model,
                    const LatencyModel& kernel_model) {
  check(policy.max_rows > 0 && policy.token_budget > 0 && policy.alignment > 0,
        "plan_iteration: policy limits must be positive");
  return Planner(state, policy, chunk_model, kernel_model).run();
}

}  // namespace tensorforge::sched
