#include "tensorforge/llama.h"

#include <string>
#include <utility>

#include "tensorforge/cpu/kernels.h"
#include "tensorforge/safetensors.h"

namespace tensorforge {

LlamaModel LlamaModel::load(const std::filesystem::path& directory, Backend& backend) {
  LlamaModel model(ModelConfig::from_file(directory / "config.json"), backend);
  const ModelConfig& c = model.config_;
  const SafetensorsFile file(directory / "model.safetensors");
  const auto load = [&](const std::string& name, const Shape& shape) {
    check(file.entry(name).shape == shape, "checkpoint: " + name + " has shape " +
                                               to_string(file.entry(name).shape) + ", expected " +
                                               to_string(shape));
    return backend.upload(file.load_f32(name));
  };

  const std::int64_t query_size = c.heads * c.head_dim;
  const std::int64_t kv_size = c.kv_heads * c.head_dim;
  model.embedding_ = load("model.embed_tokens.weight", {c.vocab_size, c.hidden_size});
  for (std::int64_t i = 0; i < c.layers; ++i) {
    const std::string prefix = "model.layers." + std::to_string(i) + ".";
    Layer layer;
    layer.attention_norm = load(prefix + "input_layernorm.weight", {c.hidden_size});
    layer.query = load(prefix + "self_attn.q_proj.weight", {query_size, c.hidden_size});
    layer.key = load(prefix + "self_attn.k_proj.weight", {kv_size, c.hidden_size});
    layer.value = load(prefix + "self_attn.v_proj.weight", {kv_size, c.hidden_size});
    layer.attention_output = load(prefix + "self_attn.o_proj.weight", {c.hidden_size, query_size});
    layer.mlp_norm = load(prefix + "post_attention_layernorm.weight", {c.hidden_size});
    layer.gate = load(prefix + "mlp.gate_proj.weight", {c.intermediate_size, c.hidden_size});
    layer.up = load(prefix + "mlp.up_proj.weight", {c.intermediate_size, c.hidden_size});
    layer.down = load(prefix + "mlp.down_proj.weight", {c.hidden_size, c.intermediate_size});
    model.layers_.push_back(std::move(layer));
  }
  model.final_norm_ = load("model.norm.weight", {c.hidden_size});
  model.output_ =
      c.tied_embeddings ? model.embedding_ : load("lm_head.weight", {c.vocab_size, c.hidden_size});

  // The tables are computed once on the host, so that every device rotates by identical angles.
  const Shape table_shape = {c.max_positions, c.head_dim / 2};
  const Tensor cos = make_host_tensor(DType::kF32, table_shape);
  const Tensor sin = make_host_tensor(DType::kF32, table_shape);
  cpu::rope_table(cos.host<float>().data(), sin.host<float>().data(), c.max_positions, c.head_dim,
                  c.rope_theta);
  model.rope_cos_ = backend.upload(cos);
  model.rope_sin_ = backend.upload(sin);
  return model;
}

Tensor LlamaModel::forward(std::span<const std::int32_t> tokens, KvCache& cache,
                           Logits logits) const {
  const ModelConfig& c = config_;
  Backend& device = *backend_;
  const auto rows = static_cast<std::int64_t>(tokens.size());
  const std::int64_t past = cache.length();
  const std::int64_t context = past + rows;
  check(rows > 0, "forward: no tokens");
  check(context <= cache.capacity(), "forward: the KV cache is full");
  check(context <= c.max_positions, "forward: sequence exceeds the model's maximum length");

  const auto scratch = [&device](Shape shape) {
    return device.allocate(DType::kF32, std::move(shape));
  };
  Tensor hidden = scratch({rows, c.hidden_size});  // The residual stream.
  const Tensor normed = scratch({rows, c.hidden_size});
  const Tensor update = scratch({rows, c.hidden_size});
  const Tensor query = scratch({rows, c.heads, c.head_dim});
  const Tensor attended = scratch({rows, c.heads, c.head_dim});
  const Tensor gate = scratch({rows, c.intermediate_size});
  const Tensor up = scratch({rows, c.intermediate_size});
  const Tensor cos = rope_cos_.slice(past, rows);
  const Tensor sin = rope_sin_.slice(past, rows);
  const Shape flat_query = {rows, c.heads * c.head_dim};
  const Shape flat_kv = {rows, c.kv_heads * c.head_dim};

  device.embed(embedding_, tokens, hidden);
  for (std::int64_t i = 0; i < c.layers; ++i) {
    const Layer& layer = layers_[static_cast<std::size_t>(i)];
    const Tensor keys = cache.keys(i, context);
    const Tensor values = cache.values(i, context);
    const Tensor new_keys = keys.slice(past, rows);
    const Tensor new_values = values.slice(past, rows);

    // hidden += attention(norm(hidden)). Keys and values are projected straight into the cache.
    device.rms_norm(hidden, layer.attention_norm, c.rms_norm_eps, normed);
    device.linear(normed, layer.query, query.reshape(flat_query));
    device.linear(normed, layer.key, new_keys.reshape(flat_kv));
    device.linear(normed, layer.value, new_values.reshape(flat_kv));
    device.apply_rope(query, cos, sin);
    device.apply_rope(new_keys, cos, sin);
    device.attention(query, keys, values, attended);
    device.linear(attended.reshape(flat_query), layer.attention_output, update);
    device.add(hidden, update);

    // hidden += down(silu(gate(norm(hidden))) * up(norm(hidden)))
    device.rms_norm(hidden, layer.mlp_norm, c.rms_norm_eps, normed);
    device.linear(normed, layer.gate, gate);
    device.linear(normed, layer.up, up);
    device.gated_silu(gate, up, gate);
    device.linear(gate, layer.down, update);
    device.add(hidden, update);
  }

  // The output projection is the largest matrix in a small model. Prefill needs only its last row.
  if (logits == Logits::kLastPosition) hidden = hidden.slice(rows - 1, 1);
  device.rms_norm(hidden, final_norm_, c.rms_norm_eps, hidden);
  const Tensor result = scratch({hidden.dim(0), c.vocab_size});
  device.linear(hidden, output_, result);
  cache.advance(rows);
  return result;
}

}  // namespace tensorforge
