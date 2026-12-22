#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "tensorforge/kv_cache.h"
#include "tensorforge/llama.h"

namespace tensorforge {

// Guesses the tokens that a model will generate next. Speculative decoding runs the guesses through
// the model in one batch, which costs little more than one token, and keeps those that the model
// would have produced itself. A bad drafter can therefore waste time but never change the output.
class Drafter {
 public:
  virtual ~Drafter() = default;

  // Up to `limit` guesses for what follows `text`, which is the prompt and everything generated so
  // far. An empty result means that there is no good guess.
  virtual std::vector<std::int32_t> draft(std::span<const std::int32_t> text,
                                          std::int64_t limit) = 0;
};

// Looks for the latest earlier place where the last few tokens also occurred, and guesses that the
// text goes on as it did there. Free, and good when the answer repeats parts of the prompt, as in
// summaries, edits of code and quotations.
class LookupDrafter final : public Drafter {
 public:
  // Tries to match `longest` tokens first and gives up below `shortest`.
  explicit LookupDrafter(std::int64_t longest = 4, std::int64_t shortest = 2);

  std::vector<std::int32_t> draft(std::span<const std::int32_t> text, std::int64_t limit) override;

 private:
  std::int64_t longest_;
  std::int64_t shortest_;
};

// Lets a smaller model with the same vocabulary guess, always taking its most likely token.
class ModelDrafter final : public Drafter {
 public:
  // The model must outlive the drafter. `max_tokens` is the longest text it can follow. Beyond that
  // it stops guessing.
  ModelDrafter(const LlamaModel& model, std::int64_t max_tokens);

  std::vector<std::int32_t> draft(std::span<const std::int32_t> text, std::int64_t limit) override;

 private:
  std::int32_t most_likely_next(std::span<const std::int32_t> tokens);

  const LlamaModel* model_;
  std::int64_t max_tokens_;
  KvBlockPool pool_;
  SequenceCache cache_{pool_};
  std::vector<std::int32_t> cached_;  // The tokens in cache_, including rejected guesses.
};

}  // namespace tensorforge
