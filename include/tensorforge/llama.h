#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

#include "tensorforge/backend.h"
#include "tensorforge/kv_cache.h"
#include "tensorforge/model_config.h"

namespace tensorforge {

enum class Logits : std::uint8_t { kNone, kLastPosition, kEveryPosition };

enum class WeightFormat : std::uint8_t {
  kCompact,  // BF16 matrices stay BF16 if the backend supports it. Everything else becomes F32.
  kF32,      // Twice the memory of BF16, and the same results on the CPU.
  kInt8,     // Matrices are quantized while loading, to 8.5 bits per weight.
  kInt4,     // 4.5 bits per weight, except 8.5 in the embedding and output matrices, whose errors
             // reach the logits directly.
};

// Parses "compact", "f32", "int8" or "int4", and throws on anything else.
WeightFormat parse_weight_format(std::string_view name);

// The new tokens of one sequence, to run at the positions that follow its cache.
struct SequenceInput {
  std::span<const std::int32_t> tokens;
  SequenceCache* cache;
  Logits logits = Logits::kLastPosition;
};

// A Llama-architecture decoder. It only decides which operations run and in what order; the backend
// does all arithmetic, so the same code drives every device. Immutable after loading.
class LlamaModel {
 public:
  // Reads config.json and model.safetensors. Throws if the backend cannot use the format. The
  // backend must outlive the model.
  static LlamaModel load(const std::filesystem::path& directory, Backend& backend,
                         WeightFormat format = WeightFormat::kCompact);

  const ModelConfig& config() const { return config_; }
  Backend& backend() const { return *backend_; }
  // Memory that the weights take. Shared matrices count once.
  std::int64_t weight_bytes() const { return weight_bytes_; }

  // Runs new tokens for a batch of sequences in one pass and appends them to the caches. Returns
  // logits [rows, vocab_size] on the backend's device: for each sequence in order, no row, one row,
  // or one per token. Prefill, chunked prefill and decoding are all this call with different token
  // counts, and one batch can mix them. All caches must share a pool. Takes the blocks it needs
  // from the pool, and throws before running anything if there are too few.
  Tensor forward(std::span<const SequenceInput> batch) const;
  Tensor forward(std::span<const std::int32_t> tokens, SequenceCache& cache,
                 Logits logits = Logits::kLastPosition) const;

 private:
  using Matrix = std::variant<Tensor, QuantizedMatrix>;

  struct Layer {
    Tensor attention_norm;
    Matrix query;
    Matrix key;
    Matrix value;
    Matrix attention_output;
    Tensor mlp_norm;
    Matrix gate;
    Matrix up;
    Matrix down;
  };

  LlamaModel(ModelConfig config, Backend& backend)
      : config_(std::move(config)), backend_(&backend) {}

  ModelConfig config_;
  Backend* backend_;
  std::int64_t weight_bytes_ = 0;
  Matrix embedding_;
  std::vector<Layer> layers_;
  Tensor final_norm_;
  Matrix output_;  // Shares storage with embedding_ when the embeddings are tied.
  Tensor rope_cos_;
  Tensor rope_sin_;
};

}  // namespace tensorforge
