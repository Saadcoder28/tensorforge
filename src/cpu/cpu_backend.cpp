#include "tensorforge/cpu/cpu_backend.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "tensorforge/cpu/kernels.h"

namespace tensorforge::cpu {
namespace {

float* data(const Tensor& tensor) { return tensor.host<float>().data(); }

}  // namespace

Tensor CpuBackend::allocate(DType dtype, Shape shape) {
  return make_host_tensor(dtype, std::move(shape));
}

std::span<const std::string_view> CpuBackend::variants(Op op) const {
  static constexpr std::string_view kLinear[] = {"tiled", "reference"};
  static constexpr std::string_view kOther[] = {"reference"};
  if (op == Op::kLinear) return kLinear;
  return kOther;
}

void CpuBackend::run_copy_from_host(const Tensor& host, const Tensor& destination) {
  if (host.size() > 0) std::memmove(destination.raw(), host.raw(), host.bytes());
}

void CpuBackend::run_copy_to_host(const Tensor& source, const Tensor& host) {
  if (host.size() > 0) std::memmove(host.raw(), source.raw(), source.bytes());
}

void CpuBackend::run_gather_rows(const Tensor& source, std::span<const std::int32_t> rows,
                                 const Tensor& out) {
  if (rows.empty()) return;
  const std::int64_t width = out.size() / out.dim(0);
  float* row = data(out);
  for (std::int32_t index : rows) {
    std::copy_n(data(source) + index * width, width, row);
    row += width;
  }
}

void CpuBackend::run_scatter_rows(const Tensor& source, std::span<const std::int32_t> rows,
                                  const Tensor& destination) {
  if (rows.empty()) return;
  const std::int64_t width = source.size() / source.dim(0);
  const float* row = data(source);
  for (std::int32_t index : rows) {
    std::copy_n(row, width, data(destination) + index * width);
    row += width;
  }
}

void CpuBackend::run_linear(const Tensor& x, const Tensor& weight, const Tensor& out) {
  if (selected_variant(Op::kLinear) == "reference") {
    linear_reference(data(x), data(weight), data(out), x.dim(0), x.dim(1), weight.dim(0));
  } else {
    linear_tiled(data(x), data(weight), data(out), x.dim(0), x.dim(1), weight.dim(0), pool_);
  }
}

void CpuBackend::run_rms_norm(const Tensor& x, const Tensor& weight, float eps, const Tensor& out) {
  cpu::rms_norm(data(x), data(weight), data(out), x.dim(0), x.dim(1), eps);
}

void CpuBackend::run_apply_rope(const Tensor& x, const Tensor& cos, const Tensor& sin,
                                std::span<const std::int32_t> positions) {
  cpu::apply_rope(data(x), data(cos), data(sin), positions, x.dim(1), x.dim(2));
}

void CpuBackend::run_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                               const AttentionBatch& batch, const Tensor& out) {
  const AttentionShape shape{.heads = q.dim(1), .kv_heads = k.dim(1), .head_dim = q.dim(2)};
  cpu::attention(data(q), data(k), data(v), data(out), shape, batch, pool_);
}

void CpuBackend::run_gated_silu(const Tensor& gate, const Tensor& up, const Tensor& out) {
  cpu::gated_silu(data(gate), data(up), data(out), gate.size());
}

void CpuBackend::run_add(const Tensor& target, const Tensor& value) {
  const auto values = value.host<const float>();
  const auto sums = target.host<float>();
  for (std::size_t i = 0; i < sums.size(); ++i) sums[i] += values[i];
}

}  // namespace tensorforge::cpu
