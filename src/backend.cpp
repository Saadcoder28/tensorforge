#include "tensorforge/backend.h"

#include <algorithm>
#include <string>

namespace tensorforge {
namespace {

void check_f32(const Tensor& tensor, DeviceType device, const char* what) {
  check(tensor.defined() && tensor.dtype() == DType::kF32 && tensor.device() == device,
        std::string(what) + ": expected an F32 tensor on the backend's device");
}

void check_weights(const Tensor& tensor, const Backend& backend, const char* what) {
  if (tensor.defined() && tensor.dtype() == DType::kBF16 && backend.supports_bf16_weights()) {
    check(tensor.device() == backend.device(), std::string(what) + ": tensor on another device");
  } else {
    check_f32(tensor, backend.device(), what);
  }
}

void check_quantized(const QuantizedMatrix& matrix, const Backend& backend, const char* what) {
  check(backend.supports_quantized_weights(),
        std::string(what) + ": this backend has no kernels for quantized weights");
  check(matrix.codes.defined() && matrix.codes.device() == backend.device() &&
            matrix.scales.defined() && matrix.scales.device() == backend.device(),
        std::string(what) + ": tensor on another device");
}

void check_shape(const Tensor& tensor, const Shape& expected, const char* what) {
  check(tensor.shape() == expected, std::string(what) + ": expected shape " + to_string(expected) +
                                        ", got " + to_string(tensor.shape()));
}

void check_rows(std::span<const std::int32_t> rows, std::int64_t limit, const char* what) {
  for (std::int32_t row : rows) {
    if (row < 0 || row >= limit) throw Error(std::string(what) + ": row out of range");
  }
}

// The shape of `tensor` with a different number of rows.
Shape with_rows(const Tensor& tensor, std::size_t rows) {
  Shape shape = tensor.shape();
  shape[0] = static_cast<std::int64_t>(rows);
  return shape;
}

std::int64_t row_width(const Tensor& tensor) {
  return tensor.dim(0) == 0 ? 0 : tensor.size() / tensor.dim(0);
}

}  // namespace

const char* op_name(Op op) {
  switch (op) {
    case Op::kGatherRows:
      return "gather_rows";
    case Op::kScatterRows:
      return "scatter_rows";
    case Op::kLinear:
      return "linear";
    case Op::kRmsNorm:
      return "rms_norm";
    case Op::kRope:
      return "rope";
    case Op::kAttention:
      return "attention";
    case Op::kGatedSilu:
      return "gated_silu";
    case Op::kAdd:
      return "add";
  }
  return "unknown";
}

template <typename Function>
void Backend::observe(Op op, std::int64_t rows, std::int64_t width, std::int64_t context,
                      Function&& function) {
  if (!observer_) {
    function();
    return;
  }
  using Clock = std::chrono::steady_clock;
  synchronize();
  const Clock::time_point start = Clock::now();
  function();
  synchronize();
  const auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
  observer_({op, selected_variant(op), rows, width, context, duration});
}

void Backend::select_variant(Op op, std::string_view name) {
  const auto names = variants(op);
  const auto found = std::find(names.begin(), names.end(), name);
  check(found != names.end(),
        std::string(op_name(op)) + " has no variant named " + std::string(name));
  variant_[static_cast<std::size_t>(op)] = static_cast<std::size_t>(found - names.begin());
}

std::string_view Backend::selected_variant(Op op) const { return variants(op)[variant_index(op)]; }

void Backend::copy_from_host(const Tensor& host, const Tensor& destination) {
  check(host.device() == DeviceType::kCpu && destination.device() == device(),
        "copy_from_host: wrong device");
  check(host.dtype() == destination.dtype() && host.shape() == destination.shape(),
        "copy_from_host: tensors differ in type or shape");
  run_copy_from_host(host, destination);
}

void Backend::copy_to_host(const Tensor& source, const Tensor& host) {
  check(host.device() == DeviceType::kCpu && source.device() == device(),
        "copy_to_host: wrong device");
  check(host.dtype() == source.dtype() && host.shape() == source.shape(),
        "copy_to_host: tensors differ in type or shape");
  run_copy_to_host(source, host);
}

Tensor Backend::upload(const Tensor& host) {
  Tensor destination = allocate(host.dtype(), host.shape());
  copy_from_host(host, destination);
  return destination;
}

QuantizedMatrix Backend::upload(const QuantizedMatrix& host) {
  return {host.bits, host.rows, host.columns, upload(host.codes), upload(host.scales)};
}

void Backend::gather_rows(const Tensor& source, std::span<const std::int32_t> rows,
                          const Tensor& out) {
  check_weights(source, *this, "gather_rows source");
  check_f32(out, device(), "gather_rows out");
  check(source.rank() >= 2, "gather_rows: source needs at least two dimensions");
  check_shape(out, with_rows(source, rows.size()), "gather_rows out");
  check_rows(rows, source.dim(0), "gather_rows");
  observe(Op::kGatherRows, out.dim(0), row_width(source), 0,
          [&] { run_gather_rows(source, rows, out); });
}

void Backend::gather_rows(const QuantizedMatrix& source, std::span<const std::int32_t> rows,
                          const Tensor& out) {
  check_quantized(source, *this, "gather_rows source");
  check_f32(out, device(), "gather_rows out");
  check_shape(out, {static_cast<std::int64_t>(rows.size()), source.columns}, "gather_rows out");
  check_rows(rows, source.rows, "gather_rows");
  observe(Op::kGatherRows, out.dim(0), source.columns, 0,
          [&] { run_gather_quantized(source, rows, out); });
}

void Backend::scatter_rows(const Tensor& source, std::span<const std::int32_t> rows,
                           const Tensor& destination) {
  check_f32(source, device(), "scatter_rows source");
  check_f32(destination, device(), "scatter_rows destination");
  check(destination.rank() >= 2, "scatter_rows: destination needs at least two dimensions");
  check_shape(source, with_rows(destination, rows.size()), "scatter_rows source");
  check_rows(rows, destination.dim(0), "scatter_rows");
  observe(Op::kScatterRows, source.dim(0), row_width(destination), 0,
          [&] { run_scatter_rows(source, rows, destination); });
}

void Backend::linear(const Tensor& x, const Tensor& weight, const Tensor& out) {
  check_f32(x, device(), "linear x");
  check_weights(weight, *this, "linear weight");
  check_f32(out, device(), "linear out");
  check(x.rank() == 2 && weight.rank() == 2, "linear: x and weight must have two dimensions");
  check_shape(weight, {weight.dim(0), x.dim(1)}, "linear weight");
  check_shape(out, {x.dim(0), weight.dim(0)}, "linear out");
  observe(Op::kLinear, x.dim(0), weight.dim(0), 0, [&] { run_linear(x, weight, out); });
}

void Backend::linear(const Tensor& x, const QuantizedMatrix& weight, const Tensor& out) {
  check_f32(x, device(), "linear x");
  check_quantized(weight, *this, "linear weight");
  check_f32(out, device(), "linear out");
  check(x.rank() == 2, "linear: x must have two dimensions");
  check_shape(x, {x.dim(0), weight.columns}, "linear x");
  check_shape(out, {x.dim(0), weight.rows}, "linear out");
  observe(Op::kLinear, x.dim(0), weight.rows, 0, [&] { run_linear_quantized(x, weight, out); });
}

void Backend::run_gather_quantized(const QuantizedMatrix&, std::span<const std::int32_t>,
                                   const Tensor&) {
  throw Error("gather_rows: no kernel for quantized weights");
}

void Backend::run_linear_quantized(const Tensor&, const QuantizedMatrix&, const Tensor&) {
  throw Error("linear: no kernel for quantized weights");
}

void Backend::rms_norm(const Tensor& x, const Tensor& weight, float eps, const Tensor& out) {
  check_f32(x, device(), "rms_norm x");
  check_f32(weight, device(), "rms_norm weight");
  check_f32(out, device(), "rms_norm out");
  check(x.rank() == 2, "rms_norm: x must have two dimensions");
  check_shape(weight, {x.dim(1)}, "rms_norm weight");
  check_shape(out, x.shape(), "rms_norm out");
  observe(Op::kRmsNorm, x.dim(0), x.dim(1), 0, [&] { run_rms_norm(x, weight, eps, out); });
}

void Backend::apply_rope(const Tensor& x, const Tensor& cos, const Tensor& sin,
                         std::span<const std::int32_t> positions) {
  check_f32(x, device(), "apply_rope x");
  check_f32(cos, device(), "apply_rope cos");
  check_f32(sin, device(), "apply_rope sin");
  check(x.rank() == 3 && x.dim(2) % 2 == 0, "apply_rope: x must be [rows, heads, even head_dim]");
  check(cos.rank() == 2 && static_cast<std::int64_t>(positions.size()) == x.dim(0),
        "apply_rope: needs a [positions, half] table and one position per row");
  check_shape(cos, {cos.dim(0), x.dim(2) / 2}, "apply_rope cos");
  check_shape(sin, cos.shape(), "apply_rope sin");
  check_rows(positions, cos.dim(0), "apply_rope");
  observe(Op::kRope, x.dim(0), x.dim(1) * x.dim(2), 0,
          [&] { run_apply_rope(x, cos, sin, positions); });
}

void Backend::attention(const Tensor& q, const Tensor& k, const Tensor& v,
                        const AttentionBatch& batch, const Tensor& out) {
  check_f32(q, device(), "attention q");
  check_f32(k, device(), "attention k");
  check_f32(v, device(), "attention v");
  check_f32(out, device(), "attention out");
  check(q.rank() == 3 && k.rank() == 3, "attention: q and k must have three dimensions");
  check(k.dim(1) > 0 && q.dim(1) % k.dim(1) == 0, "attention: kv_heads must divide heads");
  check_shape(k, {k.dim(0), k.dim(1), q.dim(2)}, "attention k");
  check_shape(v, k.shape(), "attention v");
  check_shape(out, q.shape(), "attention out");
  check(batch.block_tokens > 0, "attention: block_tokens must be positive");
  std::int64_t rows = 0;
  std::int64_t context = 0;
  for (const AttentionSequence& sequence : batch.sequences) {
    check(sequence.rows > 0 && sequence.context >= sequence.rows,
          "attention: the context must include the query rows");
    const std::int64_t needed = (sequence.context - 1) / batch.block_tokens + 1;
    check(static_cast<std::int64_t>(sequence.blocks.size()) >= needed,
          "attention: too few blocks for the context");
    check_rows(sequence.blocks, k.dim(0) / batch.block_tokens, "attention blocks");
    rows += sequence.rows;
    context += sequence.context;
  }
  check(rows == q.dim(0), "attention: the sequences do not cover the query rows");
  observe(Op::kAttention, rows, q.dim(1) * q.dim(2), context,
          [&] { run_attention(q, k, v, batch, out); });
}

void Backend::gated_silu(const Tensor& gate, const Tensor& up, const Tensor& out) {
  check_f32(gate, device(), "gated_silu gate");
  check_f32(up, device(), "gated_silu up");
  check_f32(out, device(), "gated_silu out");
  check(gate.rank() == 2, "gated_silu: gate must have two dimensions");
  check_shape(up, gate.shape(), "gated_silu up");
  check_shape(out, gate.shape(), "gated_silu out");
  observe(Op::kGatedSilu, gate.dim(0), gate.dim(1), 0, [&] { run_gated_silu(gate, up, out); });
}

void Backend::add(const Tensor& target, const Tensor& value) {
  check_f32(target, device(), "add target");
  check_f32(value, device(), "add value");
  check(target.rank() == 2, "add: target must have two dimensions");
  check_shape(value, target.shape(), "add value");
  observe(Op::kAdd, target.dim(0), target.dim(1), 0, [&] { run_add(target, value); });
}

}  // namespace tensorforge
