#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <span>
#include <string_view>

#include "tensorforge/tensor.h"

namespace tensorforge {

enum class Op : std::uint8_t { kEmbed, kLinear, kRmsNorm, kRope, kAttention, kGatedSilu, kAdd };
inline constexpr std::size_t kOpCount = 7;
const char* op_name(Op op);

// One finished kernel call. The adaptive scheduler will learn its cost model from these.
struct KernelEvent {
  Op op;
  std::string_view variant;  // Which implementation ran.
  std::int64_t rows;         // Token positions processed.
  std::int64_t width;        // Elements produced per row.
  std::int64_t context;      // Attention: keys visible to the last row. Otherwise 0.
  std::chrono::nanoseconds duration;
};
using KernelObserver = std::function<void(const KernelEvent&)>;

// Everything the model needs from a device. The public operations check shapes once for all
// backends and then call the matching run_* hook, so a new device implements hooks only.
//
// Hooks may be asynchronous: results are guaranteed to be visible to the host only after
// copy_to_host() or synchronize(). A backend is used by one thread at a time.
class Backend {
 public:
  virtual ~Backend() = default;
  Backend(const Backend&) = delete;
  Backend& operator=(const Backend&) = delete;

  virtual DeviceType device() const = 0;

  // Memory. Contents of a new tensor are unspecified.
  virtual Tensor allocate(DType dtype, Shape shape) = 0;
  void copy_from_host(const Tensor& host, const Tensor& destination);
  void copy_to_host(const Tensor& source, const Tensor& host);
  Tensor upload(const Tensor& host);
  virtual void synchronize() {}

  // Implementations of `op` that can be chosen at run time. The first is the default.
  virtual std::span<const std::string_view> variants(Op op) const = 0;
  void select_variant(Op op, std::string_view name);
  std::string_view selected_variant(Op op) const;

  // Called after every operation. An empty function turns timing off.
  void set_observer(KernelObserver observer) { observer_ = std::move(observer); }

  // out[rows, dim] = table[tokens[row], dim]
  void embed(const Tensor& table, std::span<const std::int32_t> tokens, const Tensor& out);
  // out[rows, out_dim] = x[rows, in_dim] * transpose(weight[out_dim, in_dim])
  void linear(const Tensor& x, const Tensor& weight, const Tensor& out);
  // x and out: [rows, dim]
  void rms_norm(const Tensor& x, const Tensor& weight, float eps, const Tensor& out);
  // Rotates x[rows, heads, head_dim] in place. cos and sin: [rows, head_dim / 2]
  void apply_rope(const Tensor& x, const Tensor& cos, const Tensor& sin);
  // Causal attention of the newest rows over the whole context.
  // q and out: [rows, heads, head_dim]   k and v: [context, kv_heads, head_dim]
  void attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out);
  // out = silu(gate) * up. All three have the same shape, and out may be gate or up.
  void gated_silu(const Tensor& gate, const Tensor& up, const Tensor& out);
  // target += value
  void add(const Tensor& target, const Tensor& value);

 protected:
  Backend() = default;

  std::size_t variant_index(Op op) const { return variant_[static_cast<std::size_t>(op)]; }

  virtual void run_copy_from_host(const Tensor& host, const Tensor& destination) = 0;
  virtual void run_copy_to_host(const Tensor& source, const Tensor& host) = 0;
  virtual void run_embed(const Tensor& table, std::span<const std::int32_t> tokens,
                         const Tensor& out) = 0;
  virtual void run_linear(const Tensor& x, const Tensor& weight, const Tensor& out) = 0;
  virtual void run_rms_norm(const Tensor& x, const Tensor& weight, float eps,
                            const Tensor& out) = 0;
  virtual void run_apply_rope(const Tensor& x, const Tensor& cos, const Tensor& sin) = 0;
  virtual void run_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                             const Tensor& out) = 0;
  virtual void run_gated_silu(const Tensor& gate, const Tensor& up, const Tensor& out) = 0;
  virtual void run_add(const Tensor& target, const Tensor& value) = 0;

 private:
  template <typename Function>
  void observe(Op op, std::int64_t rows, std::int64_t width, std::int64_t context,
               Function&& function);

  std::size_t variant_[kOpCount] = {};
  KernelObserver observer_;
};

}  // namespace tensorforge
