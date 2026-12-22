#include "tensorforge/drafter.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <vector>

#include "tensorforge/cpu/cpu_backend.h"
#include "tensorforge/generator.h"

namespace tensorforge {
namespace {

using Tokens = std::vector<std::int32_t>;

TEST(LookupDrafterTest, ContinuesTheLatestAndLongestMatch) {
  LookupDrafter drafter(3, 2);
  EXPECT_EQ(drafter.draft(Tokens{1, 2, 3, 4, 5, 1, 2, 3}, 2), (Tokens{4, 5}));
  EXPECT_EQ(drafter.draft(Tokens{1, 2, 3, 4, 5, 1, 2, 3}, 9), (Tokens{4, 5, 1, 2, 3}));
  // The longer match wins over the later one, and the later one among equals.
  EXPECT_EQ(drafter.draft(Tokens{1, 2, 3, 7, 2, 3, 8, 1, 2, 3}, 1), (Tokens{7}));
  EXPECT_EQ(drafter.draft(Tokens{2, 3, 7, 2, 3, 8, 9, 2, 3}, 1), (Tokens{8}));
  // A repeated token matches one position earlier.
  EXPECT_EQ(drafter.draft(Tokens{6, 6, 6, 6}, 5), (Tokens{6}));
}

TEST(LookupDrafterTest, GivesUpWithoutAMatch) {
  LookupDrafter drafter(3, 2);
  EXPECT_TRUE(drafter.draft(Tokens{3, 4, 5, 3}, 4).empty());  // Only one token matches.
  EXPECT_TRUE(drafter.draft(Tokens{1}, 4).empty());
  EXPECT_THROW(LookupDrafter(1, 2), Error);
}

// Guesses the given text, with every `period`-th guess wrong.
class ScriptedDrafter final : public Drafter {
 public:
  ScriptedDrafter(Tokens text, std::size_t period) : text_(std::move(text)), period_(period) {}

  Tokens draft(std::span<const std::int32_t> text, std::int64_t limit) override {
    EXPECT_GT(limit, 0);
    EXPECT_LE(text.size(), text_.size());
    EXPECT_TRUE(std::equal(text.begin(), text.end(), text_.begin()));
    largest_limit = std::max(largest_limit, limit);
    Tokens guesses;
    for (std::size_t i = text.size(); i < text_.size() && std::ssize(guesses) < limit; ++i) {
      guesses.push_back(++count_ % period_ == 0 ? (text_[i] + 1) % 512 : text_[i]);
    }
    return guesses;
  }

  std::int64_t largest_limit = 0;

 private:
  Tokens text_;
  std::size_t period_;
  std::size_t count_ = 0;
};

class SpeculationTest : public testing::Test {
 protected:
  // The text with and without a drafter must be the same in every respect but speed.
  GenerationResult expect_same_output(const GenerationOptions& options, std::size_t period,
                                      std::size_t cancel_after = 1000) const {
    const auto run = [&](Drafter* drafter, Tokens& seen) {
      return generate(
          model_, prompt_, options,
          [&](std::int32_t token) {
            seen.push_back(token);
            return seen.size() < cancel_after;
          },
          drafter);
    };
    Tokens expected_seen;
    const GenerationResult expected = run(nullptr, expected_seen);
    // Goes on beyond the end of the request, so that guesses past the end are possible.
    GenerationOptions longer = options;
    longer.stop_tokens.clear();
    longer.ignore_eos = true;
    longer.max_new_tokens = 128;
    Tokens text = prompt_;
    const Tokens continuation = generate(model_, prompt_, longer).tokens;
    text.insert(text.end(), continuation.begin(), continuation.end());

    ScriptedDrafter drafter(text, period);
    Tokens seen;
    const GenerationResult actual = run(&drafter, seen);
    EXPECT_EQ(actual.tokens, expected.tokens);
    EXPECT_EQ(actual.finish_reason, expected.finish_reason);
    EXPECT_EQ(seen, expected_seen);
    EXPECT_EQ(actual.decoded_tokens, expected.decoded_tokens);
    EXPECT_LE(drafter.largest_limit, options.max_draft);
    return actual;
  }

  const std::filesystem::path directory_ =
      std::filesystem::path(TENSORFORGE_FIXTURE_DIR) / "tiny_llama";
  cpu::CpuBackend backend_{2};
  LlamaModel model_ = LlamaModel::load(directory_, backend_);
  Tokens prompt_ = {5, 6, 7, 8, 9};
};

TEST_F(SpeculationTest, NeverChangesTheOutput) {
  for (float temperature : {0.0f, 1.0f}) {
    for (std::size_t period : {1u, 2u, 3u, 7u, 1000u}) {
      SCOPED_TRACE(period);
      GenerationOptions options{.max_new_tokens = 40, .ignore_eos = true};
      options.sampling = {.temperature = temperature, .top_k = 50, .seed = 3};
      const GenerationResult result = expect_same_output(options, period);
      EXPECT_EQ(result.tokens.size(), 40u);
      if (period == 1) {
        EXPECT_EQ(result.accepted_tokens, 0);
      }
    }
  }
}

TEST_F(SpeculationTest, GoodGuessesSaveSteps) {
  const GenerationResult result =
      expect_same_output({.max_new_tokens = 40, .ignore_eos = true, .max_draft = 8}, 1000);
  // The prompt gives the first token. Steps with 2, 4, 8, 8 and 8 guesses give 35 more, and the
  // last four need only 3 guesses.
  EXPECT_EQ(result.decode_steps, 6);
  EXPECT_EQ(result.drafted_tokens, 2 + 4 + 8 + 8 + 8 + 3);
  EXPECT_EQ(result.accepted_tokens, result.drafted_tokens);
  EXPECT_EQ(result.decoded_tokens, 39);
}

TEST_F(SpeculationTest, EndsAtTheSamePlace) {
  GenerationOptions options{.max_new_tokens = 40, .ignore_eos = true};
  const Tokens tokens = generate(model_, prompt_, options).tokens;
  for (std::int64_t count = 1; count < 12; ++count) {
    SCOPED_TRACE(count);
    options.max_new_tokens = count;
    expect_same_output(options, 1000);
    options.max_new_tokens = 40;
    expect_same_output(options, 1000, static_cast<std::size_t>(count));
    options.stop_tokens = {tokens[static_cast<std::size_t>(count)]};
    expect_same_output(options, 1000);
    options.stop_tokens.clear();
  }
  // Fills the 128 positions of the model.
  options.max_new_tokens = 1000;
  const GenerationResult full = expect_same_output(options, 5);
  EXPECT_EQ(full.finish_reason, FinishReason::kContextFull);
}

TEST_F(SpeculationTest, IgnoresGuessesOutsideTheVocabulary) {
  struct Invalid final : Drafter {
    Tokens draft(std::span<const std::int32_t>, std::int64_t) override { return {512, -1}; }
  } invalid;
  const GenerationOptions options{.max_new_tokens = 5, .ignore_eos = true};
  const GenerationResult result = generate(model_, prompt_, options, {}, &invalid);
  EXPECT_EQ(result.tokens, generate(model_, prompt_, options).tokens);
  EXPECT_EQ(result.drafted_tokens, 0);
}

TEST_F(SpeculationTest, AModelPredictsItself) {
  ModelDrafter drafter(model_, 64);
  const GenerationOptions options{.max_new_tokens = 30, .ignore_eos = true};
  const GenerationResult result = generate(model_, prompt_, options, {}, &drafter);
  EXPECT_EQ(result.tokens, generate(model_, prompt_, options).tokens);
  EXPECT_GT(result.accepted_tokens, 20);
  EXPECT_EQ(result.accepted_tokens, result.drafted_tokens);
}

// The cache of the draft model must forget wrong guesses and unrelated texts.
TEST_F(SpeculationTest, ModelDrafterFollowsAnyText) {
  ModelDrafter reused(model_, 20);
  // Comes back to guesses that it made for the first text and dropped for the second.
  Tokens revived = {1, 2, 3};
  for (std::int32_t guess : ModelDrafter(model_, 20).draft(revived, 3)) revived.push_back(guess);
  for (const Tokens& text : {Tokens{1, 2, 3}, Tokens{1, 2, 3, 400, 401}, revived, Tokens{1, 2},
                             Tokens{9, 8, 7, 6}, Tokens{9, 8, 7, 6}}) {
    ModelDrafter fresh(model_, 20);
    const Tokens guesses = reused.draft(text, 6);
    EXPECT_EQ(guesses.size(), 6u);
    EXPECT_EQ(guesses, fresh.draft(text, 6));
    EXPECT_EQ(guesses, generate(model_, text, {.max_new_tokens = 6, .ignore_eos = true}).tokens);
  }
  EXPECT_EQ(reused.draft(Tokens(18, 1), 6).size(), 3u);  // The third needs no room.
  EXPECT_TRUE(reused.draft(Tokens(21, 1), 6).empty());
}

}  // namespace
}  // namespace tensorforge
