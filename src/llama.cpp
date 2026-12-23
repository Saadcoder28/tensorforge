#include "tensorforge/llama.h"

#include <algorithm>
#include <string>
#include <utility>

#include "tensorforge/cpu/kernels.h"
#include "tensorforge/quantize.h"
#include "tensorforge/safetensors.h"
#include "tensorforge/thread_pool.h"

namespace tensorforge {

WeightFormat parse_weight_format(std::string_view name) {
  if (name == "compact") return WeightFormat::kCompact;
  if (name == "f32") return WeightFormat::kF32;
  if (name == "int8") return WeightFormat::kInt8;
  if (name == "int4") return WeightFormat::kInt4;
  throw Error("unknown weight format " + std::string(name) +
              ", expected compact, f32, int8 or int4");
}

LlamaModel LlamaModel::load(const std::filesystem::path& directory, Backend& backend,
                            WeightFormat format) {
  LlamaModel model(ModelConfig::from_file(directory / "config.json"), backend);
  const ModelConfig& c = model.config_;
  const SafetensorsFile file(directory / "model.safetensors");
  const auto check_shape = [&](const std::string& name, const Shape& shape) {
    check(file.entry(name).shape == shape, "checkpoint: " + name + " has shape " +
                                               to_string(file.entry(name).shape) + ", expected " +
                                               to_string(shape));
  };
  const auto load_vector = [&](const std::string& name) {
    check_shape(name, {c.hidden_size});
    const Tensor tensor = backend.upload(file.load_f32(name));
    model.weight_bytes_ += static_cast<std::int64_t>(tensor.bytes());
    return tensor;
  };
  const bool quantized = format == WeightFormat::kInt8 || format == WeightFormat::kInt4;
  check(!quantized || backend.supports_quantized_weights(),
        "this backend has no kernels for quantized weights");
  ThreadPool pool(quantized ? 0 : 1);
  const auto load = [&](const std::string& name, const Shape& shape,
                        QuantBits bits = QuantBits::k4) -> Matrix {
    check_shape(name, shape);
    if (quantized) {
      if (format == WeightFormat::kInt8) bits = QuantBits::k8;
      const QuantizedMatrix matrix = backend.upload(quantize(file.load_f32(name), bits, pool));
      model.weight_bytes_ += static_cast<std::int64_t>(matrix.bytes());
      return matrix;
    }
    const bool keep = format == WeightFormat::kCompact && backend.supports_bf16_weights() &&
                      file.entry(name).dtype == DType::kBF16;
    const Tensor tensor = backend.upload(keep ? file.load(name) : file.load_f32(name));
    model.weight_bytes_ += static_cast<std::int64_t>(tensor.bytes());
    return tensor;
  };

  const std::int64_t query_size = c.heads * c.head_dim;
  const std::int64_t kv_size = c.kv_heads * c.head_dim;
  model.embedding_ =
      load("model.embed_tokens.weight", {c.vocab_size, c.hidden_size}, QuantBits::k8);
  for (std::int64_t i = 0; i < c.layers; ++i) {
    const std::string prefix = "model.layers." + std::to_string(i) + ".";
    Layer layer;
    layer.attention_norm = load_vector(prefix + "input_layernorm.weight");
    layer.query = load(prefix + "self_attn.q_proj.weight", {query_size, c.hidden_size});
    layer.key = load(prefix + "self_attn.k_proj.weight", {kv_size, c.hidden_size});
    layer.value = load(prefix + "self_attn.v_proj.weight", {kv_size, c.hidden_size});
    layer.attention_output = load(prefix + "self_attn.o_proj.weight", {c.hidden_size, query_size});
    layer.mlp_norm = load_vector(prefix + "post_attention_layernorm.weight");
    layer.gate = load(prefix + "mlp.gate_proj.weight", {c.intermediate_size, c.hidden_size});
    layer.up = load(prefix + "mlp.up_proj.weight", {c.intermediate_size, c.hidden_size});
    layer.down = load(prefix + "mlp.down_proj.weight", {c.hidden_size, c.intermediate_size});
    model.layers_.push_back(std::move(layer));
  }
  model.final_norm_ = load_vector("model.norm.weight");
  model.output_ = c.tied_embeddings
                      ? model.embedding_
                      : load("lm_head.weight", {c.vocab_size, c.hidden_size}, QuantBits::k8);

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

Tensor LlamaModel::forward(std::span<const std::int32_t> tokens, SequenceCache& cache,
                           Logits logits) const {
  const SequenceInput input{tokens, &cache, logits};
  return forward({&input, 1});
}

Tensor LlamaModel::forward(std::span<const SequenceInput> batch) const {
  const ModelConfig& c = config_;
  Backend& device = *backend_;
  check(!batch.empty(), "forward: the batch is empty");
  const KvBlockPool& pool = batch.front().cache->pool();

  std::vector<std::int32_t> tokens;
  std::vector<std::int32_t> positions;
  std::vector<std::int32_t> cache_rows;  // Where each new key and value is stored.
  std::vector<std::int32_t> logit_rows;  // Which hidden states become logits.
  for (const SequenceInput& input : batch) {
    const auto rows = static_cast<std::int64_t>(input.tokens.size());
    const std::int64_t past = input.cache->length();
    check(rows > 0, "forward: a sequence has no tokens");
    check(&input.cache->pool() == &pool, "forward: caches must share a pool");
    check(
        std::count_if(batch.begin(), batch.end(),
                      [&](const SequenceInput& other) { return other.cache == input.cache; }) == 1,
        "forward: a sequence appears twice in the batch");
    check(past + rows <= c.max_positions, "forward: sequence exceeds the model's maximum length");
    for (std::int32_t token : input.tokens) {
      check(token >= 0 && token < c.vocab_size, "forward: token id out of range");
    }
    check(input.cache->try_reserve(past + rows), "forward: the KV cache is full");
    for (std::int64_t i = 0; i < rows; ++i) {
      const bool last = input.logits == Logits::kLastPosition && i + 1 == rows;
      if (last || input.logits == Logits::kEveryPosition) {
        logit_rows.push_back(static_cast<std::int32_t>(tokens.size()));
      }
      tokens.push_back(input.tokens[static_cast<std::size_t>(i)]);
      positions.push_back(static_cast<std::int32_t>(past + i));
      cache_rows.push_back(input.cache->row(past + i));
    }
  }
  // Only now, because reserving may move the block lists that the spans point into.
  std::vector<AttentionSequence> sequences;
  for (const SequenceInput& input : batch) {
    const auto rows = static_cast<std::int64_t>(input.tokens.size());
    sequences.push_back({rows, input.cache->length() + rows, input.cache->blocks()});
  }
  const AttentionBatch attention_batch{sequences, pool.block_tokens()};

  const auto rows = static_cast<std::int64_t>(tokens.size());
  const auto scratch = [&device](Shape shape) {
    return device.allocate(DType::kF32, std::move(shape));
  };
  const Tensor hidden = scratch({rows, c.hidden_size});  // The residual stream.
  const Tensor normed = scratch({rows, c.hidden_size});
  const Tensor update = scratch({rows, c.hidden_size});
  const Tensor query = scratch({rows, c.heads, c.head_dim});
  const Tensor key = scratch({rows, c.kv_heads, c.head_dim});
  const Tensor value = scratch({rows, c.kv_heads, c.head_dim});
  const Tensor attended = scratch({rows, c.heads, c.head_dim});
  const Tensor gate = scratch({rows, c.intermediate_size});
  const Tensor up = scratch({rows, c.intermediate_size});
  const Shape flat_query = {rows, c.heads * c.head_dim};
  const Shape flat_kv = {rows, c.kv_heads * c.head_dim};

  const auto linear = [&device](const Tensor& x, const Matrix& weight, const Tensor& out) {
    std::visit([&](const auto& matrix) { device.linear(x, matrix, out); }, weight);
  };

  std::visit([&](const auto& table) { device.gather_rows(table, tokens, hidden); }, embedding_);
  for (std::int64_t i = 0; i < c.layers; ++i) {
    const Layer& layer = layers_[static_cast<std::size_t>(i)];

    // hidden += attention(norm(hidden))
    device.rms_norm(hidden, layer.attention_norm, c.rms_norm_eps, normed);
    linear(normed, layer.query, query.reshape(flat_query));
    linear(normed, layer.key, key.reshape(flat_kv));
    linear(normed, layer.value, value.reshape(flat_kv));
    device.apply_rope(query, rope_cos_, rope_sin_, positions);
    device.apply_rope(key, rope_cos_, rope_sin_, positions);
    device.scatter_rows(key, cache_rows, pool.keys(i));
    device.scatter_rows(value, cache_rows, pool.values(i));
    device.attention(query, pool.keys(i), pool.values(i), attention_batch, attended);
    linear(attended.reshape(flat_query), layer.attention_output, update);
    device.add(hidden, update);

    // hidden += down(silu(gate(norm(hidden))) * up(norm(hidden)))
    device.rms_norm(hidden, layer.mlp_norm, c.rms_norm_eps, normed);
    linear(normed, layer.gate, gate);
    linear(normed, layer.up, up);
    device.gated_silu(gate, up, gate);
    linear(gate, layer.down, update);
    device.add(hidden, update);
  }

  // The output projection is the largest matrix in a small model, so it runs only where needed.
  const auto outputs = static_cast<std::int64_t>(logit_rows.size());
  const Tensor selected = scratch({outputs, c.hidden_size});
  device.gather_rows(hidden, logit_rows, selected);
  device.rms_norm(selected, final_norm_, c.rms_norm_eps, selected);
  const Tensor result = scratch({outputs, c.vocab_size});
  linear(selected, output_, result);
  for (const SequenceInput& input : batch) {
    input.cache->advance(static_cast<std::int64_t>(input.tokens.size()));
  }
  return result;
}

}  // namespace tensorforge
