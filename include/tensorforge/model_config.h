#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace tensorforge {

// The parts of a Hugging Face config.json that shape a Llama-style model.
struct ModelConfig {
  std::int64_t vocab_size = 0;
  std::int64_t hidden_size = 0;
  std::int64_t intermediate_size = 0;
  std::int64_t layers = 0;
  std::int64_t heads = 0;
  std::int64_t kv_heads = 0;
  std::int64_t head_dim = 0;
  std::int64_t max_positions = 0;
  float rms_norm_eps = 0;
  double rope_theta = 0;
  bool tied_embeddings = false;
  std::vector<std::int32_t> eos_tokens;

  // Throws if the file describes something the model code does not implement, such as RoPE scaling
  // or biases. Loading it anyway would run and quietly produce wrong text.
  static ModelConfig from_file(const std::filesystem::path& path);
};

}  // namespace tensorforge
