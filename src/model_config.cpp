#include "tensorforge/model_config.h"

#include "tensorforge/error.h"
#include "tensorforge/json.h"

namespace tensorforge {
namespace {

std::int64_t positive(const json::Value& root, const char* key) {
  const std::int64_t value = root.at(key).as_int();
  check(value > 0, std::string("config: ") + key + " must be positive");
  return value;
}

void check_default_rope(const json::Value& rope) {
  const json::Value* type = rope.find_set("rope_type");
  if (type == nullptr) type = rope.find_set("type");
  check(type == nullptr || type->as_string() == "default", "config: RoPE scaling is not supported");
}

// Transformers 5 writes rope_parameters.rope_theta. Earlier versions write rope_theta.
double read_rope_theta(const json::Value& root) {
  if (const json::Value* scaling = root.find_set("rope_scaling")) check_default_rope(*scaling);
  if (const json::Value* parameters = root.find_set("rope_parameters")) {
    check_default_rope(*parameters);
    return parameters->at("rope_theta").as_double();
  }
  const json::Value* theta = root.find_set("rope_theta");
  return theta != nullptr ? theta->as_double() : 10000.0;
}

}  // namespace

ModelConfig ModelConfig::from_file(const std::filesystem::path& path) {
  const json::Value root = json::parse_file(path);
  check(root.at("model_type").as_string() == "llama", "config: only llama models are supported");
  check(root.at("hidden_act").as_string() == "silu",
        "config: only the silu activation is supported");
  for (const char* key : {"attention_bias", "mlp_bias", "rope_interleaved"}) {
    const json::Value* value = root.find_set(key);
    check(value == nullptr || !value->as_bool(), std::string("config: ") + key + " is unsupported");
  }

  ModelConfig config;
  config.vocab_size = positive(root, "vocab_size");
  config.hidden_size = positive(root, "hidden_size");
  config.intermediate_size = positive(root, "intermediate_size");
  config.layers = positive(root, "num_hidden_layers");
  config.heads = positive(root, "num_attention_heads");
  config.kv_heads =
      root.find_set("num_key_value_heads") ? positive(root, "num_key_value_heads") : config.heads;
  config.max_positions = positive(root, "max_position_embeddings");
  if (root.find_set("head_dim")) {
    config.head_dim = positive(root, "head_dim");
  } else {
    check(config.hidden_size % config.heads == 0, "config: heads must divide hidden_size");
    config.head_dim = config.hidden_size / config.heads;
  }
  check(config.heads % config.kv_heads == 0, "config: kv_heads must divide heads");
  check(config.head_dim % 2 == 0, "config: RoPE needs an even head_dim");
  config.rms_norm_eps = static_cast<float>(root.at("rms_norm_eps").as_double());
  config.rope_theta = read_rope_theta(root);
  check(config.rope_theta > 0, "config: rope_theta must be positive");
  if (const json::Value* tied = root.find_set("tie_word_embeddings")) {
    config.tied_embeddings = tied->as_bool();
  }
  if (const json::Value* eos = root.find_set("eos_token_id")) {
    if (eos->is_array()) {
      for (const json::Value& token : eos->as_array()) {
        config.eos_tokens.push_back(static_cast<std::int32_t>(token.as_int()));
      }
    } else {
      config.eos_tokens.push_back(static_cast<std::int32_t>(eos->as_int()));
    }
  }
  return config;
}

}  // namespace tensorforge
