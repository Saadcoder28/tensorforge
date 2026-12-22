#include "tensorforge/llama.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "tensorforge/cpu/cpu_backend.h"
#include "tensorforge/safetensors.h"

namespace tensorforge {
namespace {

const std::filesystem::path kModel = std::filesystem::path(TENSORFORGE_FIXTURE_DIR) / "tiny_llama";

float largest_difference(const Tensor& a, const Tensor& b) {
  EXPECT_EQ(a.shape(), b.shape());
  float largest = 0.0f;
  for (std::size_t i = 0; i < a.host<float>().size(); ++i) {
    largest = std::max(largest, std::abs(a.host<float>()[i] - b.host<float>()[i]));
  }
  return largest;
}

std::vector<std::int32_t> load_tokens(const SafetensorsFile& file, const char* name) {
  const auto bytes = file.entry(name).bytes;
  std::vector<std::int32_t> tokens(bytes.size() / sizeof(std::int32_t));
  std::memcpy(tokens.data(), bytes.data(), bytes.size());
  return tokens;
}

class LlamaTest : public testing::Test {
 protected:
  cpu::CpuBackend backend_{2};
  LlamaModel model_ = LlamaModel::load(kModel, backend_);
  SafetensorsFile reference_{kModel / "reference.safetensors"};
  std::vector<std::int32_t> tokens_ = load_tokens(reference_, "tokens");
  Tensor expected_ = reference_.load_f32("logits");
};

// The reference logits span roughly +-10, and float32 resolves that range to about 1e-6.
constexpr float kTolerance = 5e-5f;

TEST_F(LlamaTest, LogitsMatchTransformers) {
  for (const char* variant : {"tiled", "reference"}) {
    backend_.select_variant(Op::kLinear, variant);
    KvBlockPool pool(backend_, model_.config(), 10, 4);
    SequenceCache cache(pool);
    const Tensor logits = model_.forward(tokens_, cache, Logits::kEveryPosition);
    EXPECT_LT(largest_difference(logits, expected_), kTolerance) << variant;
    EXPECT_EQ(cache.length(), 40);
  }
}

TEST_F(LlamaTest, CompactWeightsGiveTheSameLogits) {
  const LlamaModel wide = LlamaModel::load(kModel, backend_, WeightFormat::kF32);
  std::vector<std::vector<float>> logits;
  for (const LlamaModel* model : std::initializer_list<const LlamaModel*>{&model_, &wide}) {
    KvBlockPool pool(backend_, model->config(), 10, 4);
    SequenceCache cache(pool);
    const Tensor result = model->forward(tokens_, cache, Logits::kEveryPosition);
    const auto values = result.host<float>();
    logits.emplace_back(values.begin(), values.end());
  }
  EXPECT_EQ(logits[0], logits[1]);
}

// Splitting the sequence differently must not change any prediction. This is what catches wrong
// positions, a stale cache or a mask that is off by one.
TEST_F(LlamaTest, CachedChunksMatchTransformers) {
  for (std::size_t chunk : {1u, 7u, 39u}) {
    KvBlockPool pool(backend_, model_.config(), 10, 4);
    SequenceCache cache(pool);
    for (std::size_t start = 0; start < tokens_.size(); start += chunk) {
      const std::size_t count = std::min(chunk, tokens_.size() - start);
      const Tensor logits =
          model_.forward(std::span(tokens_).subspan(start, count), cache, Logits::kLastPosition);
      const auto last = static_cast<std::int64_t>(start + count - 1);
      EXPECT_LT(largest_difference(logits, expected_.slice(last, 1)), kTolerance)
          << "chunk " << chunk << " position " << last;
    }
  }
}

TEST_F(LlamaTest, TruncatedCacheReplaysTheSameLogits) {
  KvBlockPool pool(backend_, model_.config(), 10, 4);
  SequenceCache cache(pool);
  model_.forward(std::span(tokens_).first(30), cache);
  cache.truncate(10);
  const Tensor logits = model_.forward(std::span(tokens_).subspan(10, 5), cache);
  EXPECT_LT(largest_difference(logits, expected_.slice(14, 1)), kTolerance);
}

TEST_F(LlamaTest, FailedForwardLeavesTheCacheUsable) {
  KvBlockPool pool(backend_, model_.config(), 3, 4);
  SequenceCache cache(pool);
  model_.forward(std::span(tokens_).first(10), cache);
  EXPECT_THROW(model_.forward(std::span(tokens_).first(3), cache), Error);
  const std::vector<std::int32_t> bad = {static_cast<std::int32_t>(model_.config().vocab_size)};
  EXPECT_THROW(model_.forward(bad, cache), Error);
  EXPECT_THROW(model_.forward({}, cache), Error);
  EXPECT_EQ(cache.length(), 10);
  const Tensor logits = model_.forward(std::span(tokens_).subspan(10, 2), cache);
  EXPECT_LT(largest_difference(logits, expected_.slice(11, 1)), kTolerance);
}

// Sequences of different lengths share each pass, some prefilling and some decoding, and their
// blocks interleave in the pool. Each must predict exactly what it predicts alone.
TEST_F(LlamaTest, BatchedSequencesMatchTransformers) {
  KvBlockPool pool(backend_, model_.config(), 42, 3);  // Exactly enough.
  struct Sequence {
    std::size_t chunk;
    std::size_t done;
    SequenceCache cache;
  };
  std::vector<Sequence> sequences;
  for (std::size_t chunk : {1u, 5u, 13u}) sequences.push_back({chunk, 0, SequenceCache(pool)});
  while (true) {
    std::vector<SequenceInput> batch;
    std::vector<std::int64_t> last;
    for (Sequence& sequence : sequences) {
      const std::size_t count = std::min(sequence.chunk, tokens_.size() - sequence.done);
      if (count == 0) continue;
      batch.push_back({std::span(tokens_).subspan(sequence.done, count), &sequence.cache});
      sequence.done += count;
      last.push_back(static_cast<std::int64_t>(sequence.done) - 1);
    }
    if (batch.empty()) break;
    const Tensor logits = model_.forward(batch);
    ASSERT_EQ(logits.dim(0), static_cast<std::int64_t>(last.size()));
    for (std::size_t i = 0; i < last.size(); ++i) {
      EXPECT_LT(largest_difference(logits.slice(static_cast<std::int64_t>(i), 1),
                                   expected_.slice(last[i], 1)),
                kTolerance);
    }
  }
}

TEST_F(LlamaTest, RejectsInvalidBatches) {
  KvBlockPool pool(backend_, model_.config(), 4, 4);
  KvBlockPool other_pool(backend_, model_.config(), 4, 4);
  SequenceCache a(pool);
  SequenceCache b(other_pool);
  const auto tokens = std::span<const std::int32_t>(tokens_).first(2);
  const std::vector<SequenceInput> twice = {{tokens, &a}, {tokens, &a}};
  EXPECT_THROW(model_.forward(twice), Error);
  const std::vector<SequenceInput> two_pools = {{tokens, &a}, {tokens, &b}};
  EXPECT_THROW(model_.forward(two_pools), Error);
  EXPECT_THROW(model_.forward(std::span<const SequenceInput>{}), Error);
  EXPECT_EQ(a.length(), 0);
}

TEST(ModelConfigTest, RejectsUnsupportedArchitectures) {
  const std::filesystem::path path =
      std::filesystem::path(testing::TempDir()) / "tensorforge_unsupported_config.json";
  const std::string common =
      R"("vocab_size":8,"hidden_size":8,"intermediate_size":8,"num_hidden_layers":1,)"
      R"("num_attention_heads":2,"max_position_embeddings":8,"rms_norm_eps":1e-5,)";
  const auto load = [&](const std::string& rest) {
    std::ofstream(path) << "{" << common << rest << "}";
    return ModelConfig::from_file(path);
  };
  const ModelConfig config =
      load(R"("model_type":"llama","hidden_act":"silu","rope_theta":500,"eos_token_id":[1,2])");
  EXPECT_EQ(config.kv_heads, 2);
  EXPECT_EQ(config.head_dim, 4);
  EXPECT_EQ(config.rope_theta, 500.0);
  EXPECT_EQ(config.eos_tokens, (std::vector<std::int32_t>{1, 2}));
  for (const char* rest :
       {R"("model_type":"gpt2","hidden_act":"silu")", R"("model_type":"llama","hidden_act":"gelu")",
        R"("model_type":"llama","hidden_act":"silu","mlp_bias":true)",
        R"("model_type":"llama","hidden_act":"silu","num_key_value_heads":3)",
        R"("model_type":"llama","hidden_act":"silu","rope_scaling":{"rope_type":"llama3"})"}) {
    EXPECT_THROW(load(rest), Error) << rest;
  }
  std::filesystem::remove(path);
}

}  // namespace
}  // namespace tensorforge
