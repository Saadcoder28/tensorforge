#include "tensorforge/backend.h"

#include <algorithm>
#include <string>

namespace tensorforge {
namespace {

void check_f32(const Tensor& tensor, DeviceType device, const char* what) {
  check(tensor.defined() && tensor.dtype() == DType::kF32 && tensor.device() == device,
        std::string(what) + ": expected an F32 tensor on the backend's device");
}

void check_shape(const Tensor& tensor, const Shape& expected, const char* what) {
  check(tensor.shape() == expected, std::string(what) + ": expected shape " + to_string(expected) +
                                        ", got " + to_string(tensor.shape()));
}

}  // namespace

const char* op_name(Op op) {
  switch (op) {
    case Op::kEmbed:
      return "embed";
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

void Backend::embed(const Tensor& table, std::span<const std::int32_t> tokens, const Tensor& out) {
  check_f32(table, device(), "embed table");
  check_f32(out, device(), "embed out");
  check(table.rank() == 2, "embed: table must have two dimensions");
  check_shape(out, {static_cast<std::int64_t>(tokens.size()), table.dim(1)}, "embed out");
  for (std::int32_t token : tokens) {
    check(token >= 0 && token < table.dim(0), "embed: token id out of range");
  }
  observe(Op::kEmbed, out.dim(0), out.dim(1), 0, [&] { run_embed(table, tokens, out); });
}

void Backend::linear(const Tensor& x, const Tensor& weight, const Tensor& out) {
  check_f32(x, device(), "linear x");
  check_f32(weight, device(), "linear weight");
  check_f32(out, device(), "linear out");
  check(x.rank() == 2 && weight.rank() == 2, "linear: x and weight must have two dimensions");
  check_shape(weight, {weight.dim(0), x.dim(1)}, "linear weight");
  check_shape(out, {x.dim(0), weight.dim(0)}, "linear out");
  observe(Op::kLinear, x.dim(0), weight.dim(0), 0, [&] { run_linear(x, weight, out); });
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

void Backend::apply_rope(const Tensor& x, const Tensor& cos, const Tensor& sin) {
  check_f32(x, device(), "apply_rope x");
  check_f32(cos, device(), "apply_rope cos");
  check_f32(sin, device(), "apply_rope sin");
  check(x.rank() == 3 && x.dim(2) % 2 == 0, "apply_rope: x must be [rows, heads, even head_dim]");
  check_shape(cos, {x.dim(0), x.dim(2) / 2}, "apply_rope cos");
  check_shape(sin, cos.shape(), "apply_rope sin");
  observe(Op::kRope, x.dim(0), x.dim(1) * x.dim(2), 0, [&] { run_apply_rope(x, cos, sin); });
}

void Backend::attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out) {
  check_f32(q, device(), "attention q");
  check_f32(k, device(), "attention k");
  check_f32(v, device(), "attention v");
  check_f32(out, device(), "attention out");
  check(q.rank() == 3 && k.rank() == 3, "attention: q and k must have three dimensions");
  check(k.dim(1) > 0 && q.dim(1) % k.dim(1) == 0, "attention: kv_heads must divide heads");
  check(k.dim(0) >= q.dim(0), "attention: the context must include the query rows");
  check_shape(k, {k.dim(0), k.dim(1), q.dim(2)}, "attention k");
  check_shape(v, k.shape(), "attention v");
  check_shape(out, q.shape(), "attention out");
  observe(Op::kAttention, q.dim(0), q.dim(1) * q.dim(2), k.dim(0),
          [&] { run_attention(q, k, v, out); });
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
