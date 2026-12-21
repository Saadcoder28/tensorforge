#include "tensorforge/generator.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <span>
#include <vector>

#include "tensorforge/cpu/cpu_backend.h"
#include "tensorforge/safetensors.h"

namespace tensorforge {
namespace {

constexpr std::size_t kPromptSize = 8;

class GeneratorTest : public testing::Test {
 protected:
  GeneratorTest() {
    const SafetensorsFile file(directory_ / "reference.safetensors");
    const auto bytes = file.entry("generated").bytes;
    sequence_.resize(bytes.size() / sizeof(std::int32_t));
    std::memcpy(sequence_.data(), bytes.data(), bytes.size());
  }

  std::span<const std::int32_t> prompt() const { return std::span(sequence_).first(kPromptSize); }
  std::vector<std::int32_t> expected() const {
    return {sequence_.begin() + kPromptSize, sequence_.end()};
  }

  std::filesystem::path directory_ = std::filesystem::path(TENSORFORGE_FIXTURE_DIR) / "tiny_llama";
  cpu::CpuBackend backend_{2};
  LlamaModel model_ = LlamaModel::load(directory_, backend_);
  std::vector<std::int32_t> sequence_;  // Prompt and greedy continuation from Transformers.
};

TEST_F(GeneratorTest, GreedyOutputMatchesTransformers) {
  for (std::int64_t chunk : {0, 1, 3}) {
    const GenerationResult result = generate(
        model_, prompt(), {.max_new_tokens = 32, .ignore_eos = true, .prefill_chunk = chunk});
    EXPECT_EQ(result.tokens, expected()) << "prefill chunk " << chunk;
    EXPECT_EQ(result.finish_reason, FinishReason::kMaxNewTokens);
    EXPECT_EQ(result.decode_steps, 31);
  }
}

TEST_F(GeneratorTest, StopsBeforeAStopToken) {
  const auto full = expected();
  const std::int32_t stop = full[5];
  const auto first = std::find(full.begin(), full.end(), stop);
  const GenerationResult result =
      generate(model_, prompt(), {.max_new_tokens = 32, .stop_tokens = {stop}, .ignore_eos = true});
  EXPECT_EQ(result.finish_reason, FinishReason::kStopToken);
  EXPECT_EQ(result.tokens, std::vector<std::int32_t>(full.begin(), first));
}

TEST_F(GeneratorTest, StreamsEveryTokenAndCancels) {
  std::vector<std::int32_t> streamed;
  const GenerationResult result =
      generate(model_, prompt(), {.ignore_eos = true}, [&](std::int32_t token) {
        streamed.push_back(token);
        return streamed.size() < 4;
      });
  EXPECT_EQ(result.finish_reason, FinishReason::kCancelled);
  EXPECT_EQ(streamed.size(), 4u);
  EXPECT_EQ(streamed, result.tokens);
}

TEST_F(GeneratorTest, StopsWhenTheContextIsFull) {
  const GenerationResult result =
      generate(model_, prompt(), {.max_new_tokens = 1000, .ignore_eos = true});
  EXPECT_EQ(result.finish_reason, FinishReason::kContextFull);
  // Every position is used, plus the final token that is never fed back.
  EXPECT_EQ(result.tokens.size(),
            static_cast<std::size_t>(model_.config().max_positions) - kPromptSize + 1);
}

TEST_F(GeneratorTest, RejectsBadRequests) {
  EXPECT_THROW(generate(model_, {}, {}), Error);
  EXPECT_THROW(generate(model_, prompt(), {.max_new_tokens = 0}), Error);
  EXPECT_THROW(generate(model_, std::vector<std::int32_t>(129, 1), {}), Error);
}

}  // namespace
}  // namespace tensorforge
