// Compares a real checkpoint with Transformers. Needs files that are too large to commit, so it is
// skipped unless TENSORFORGE_MODEL_DIR names a model prepared by tools/make_model_reference.py.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "backend_check.h"
#include "tensorforge/cpu/cpu_backend.h"
#include "tensorforge/generator.h"
#include "tensorforge/json.h"
#include "tensorforge/safetensors.h"
#include "tensorforge/tokenizer.h"

namespace tensorforge {
namespace {

std::vector<std::int32_t> token_list(const json::Value& value) {
  std::vector<std::int32_t> tokens;
  for (const json::Value& token : value.as_array()) {
    tokens.push_back(static_cast<std::int32_t>(token.as_int()));
  }
  return tokens;
}

TEST(ModelReferenceTest, TokensLogitsAndGreedyTextMatchTransformers) {
  const char* directory_name = std::getenv("TENSORFORGE_MODEL_DIR");
  if (directory_name == nullptr) GTEST_SKIP() << "TENSORFORGE_MODEL_DIR is not set";
  const std::filesystem::path directory = directory_name;

  cpu::CpuBackend backend;
  const Tokenizer tokenizer(directory / "tokenizer.json");
  const LlamaModel model = LlamaModel::load(directory, backend);
  const SafetensorsFile reference(directory / "reference" / "logits.safetensors");
  const json::Value cases = json::parse_file(directory / "reference" / "cases.json");

  float largest = 0.0f;
  std::size_t index = 0;
  for (const json::Value& test_case : cases.as_array()) {
    SCOPED_TRACE("case " + std::to_string(index));
    const auto tokens = token_list(test_case.at("tokens"));
    ASSERT_EQ(tokenizer.encode(test_case.at("text").as_string()), tokens);

    const Tensor expected = reference.load_f32("logits." + std::to_string(index));
    KvBlockPool pool(backend, model.config(), 64, 16);
    SequenceCache cache(pool);
    const Tensor all = model.forward(tokens, cache, Logits::kEveryPosition);
    const Tensor actual = all.slice(all.dim(0) - expected.dim(0), expected.dim(0));
    for (std::size_t i = 0; i < expected.host<float>().size(); ++i) {
      largest = std::max(largest, std::abs(actual.host<float>()[i] - expected.host<float>()[i]));
    }

    auto greedy = token_list(test_case.at("greedy"));
    const auto& eos = model.config().eos_tokens;
    while (!greedy.empty() && std::count(eos.begin(), eos.end(), greedy.back()) > 0) {
      greedy.pop_back();
    }
    const std::int64_t new_tokens = test_case.at("new_tokens").as_int();
    EXPECT_EQ(generate(model, tokens, {.max_new_tokens = new_tokens}).tokens, greedy);
    ++index;
  }
  std::printf("largest logit difference: %g\n", static_cast<double>(largest));
  EXPECT_LT(largest, 1e-3f);
}

// The check that a GPU has to pass. The kernels of the CPU backend must pass it too.
TEST(ModelReferenceTest, CpuKernelsAgreeOnAPretrainedModel) {
  const char* directory = std::getenv("TENSORFORGE_MODEL_DIR");
  if (directory == nullptr) GTEST_SKIP() << "TENSORFORGE_MODEL_DIR is not set";
  cpu::CpuBackend backend;
  EXPECT_LT(testing_support::largest_pretrained_difference(backend, directory, 300, 8), 1e-3f);
}

}  // namespace
}  // namespace tensorforge
