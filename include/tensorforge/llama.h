#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

#include "tensorforge/backend.h"
#include "tensorforge/kv_cache.h"
#include "tensorforge/model_config.h"

namespace tensorforge {

enum class Logits : std::uint8_t { kLastPosition, kEveryPosition };

// A Llama-architecture decoder. It only decides which operations run and in what order; the backend
// does all arithmetic, so the same code drives every device. Immutable after loading.
class LlamaModel {
 public:
  // Reads config.json and model.safetensors. The backend must outlive the model.
  static LlamaModel load(const std::filesystem::path& directory, Backend& backend);

  const ModelConfig& config() const { return config_; }
  Backend& backend() const { return *backend_; }

  // Runs `tokens` at the positions that follow the cache and appends them to it. Returns logits
  // [rows, vocab_size] on the backend's device, with one row or one per token. Prefill, chunked
  // prefill and single-token decoding are all this call, with different token counts.
  Tensor forward(std::span<const std::int32_t> tokens, KvCache& cache,
                 Logits logits = Logits::kLastPosition) const;

 private:
  struct Layer {
    Tensor attention_norm;
    Tensor query;
    Tensor key;
    Tensor value;
    Tensor attention_output;
    Tensor mlp_norm;
    Tensor gate;
    Tensor up;
    Tensor down;
  };

  LlamaModel(ModelConfig config, Backend& backend)
      : config_(std::move(config)), backend_(&backend) {}

  ModelConfig config_;
  Backend* backend_;
  Tensor embedding_;
  std::vector<Layer> layers_;
  Tensor final_norm_;
  Tensor output_;  // Shares storage with embedding_ when the embeddings are tied.
  Tensor rope_cos_;
  Tensor rope_sin_;
};

}  // namespace tensorforge
