#pragma once

#include "tensorforge/backend.h"
#include "tensorforge/thread_pool.h"

namespace tensorforge::cpu {

// The reference backend. The linear op has two variants: "tiled", the default, and "reference", a
// plain loop in double precision that serves as the oracle.
class CpuBackend final : public Backend {
 public:
  // `threads` counts the calling thread. Zero means one per hardware thread.
  explicit CpuBackend(int threads = 0) : pool_(threads) {}

  DeviceType device() const override { return DeviceType::kCpu; }
  Tensor allocate(DType dtype, Shape shape) override;
  std::span<const std::string_view> variants(Op op) const override;
  bool supports_bf16_weights() const override { return true; }
  bool supports_quantized_weights() const override { return true; }
  int threads() const { return pool_.size(); }

 private:
  void run_copy_from_host(const Tensor& host, const Tensor& destination) override;
  void run_copy_to_host(const Tensor& source, const Tensor& host) override;
  void run_gather_rows(const Tensor& source, std::span<const std::int32_t> rows,
                       const Tensor& out) override;
  void run_scatter_rows(const Tensor& source, std::span<const std::int32_t> rows,
                        const Tensor& destination) override;
  void run_linear(const Tensor& x, const Tensor& weight, const Tensor& out) override;
  void run_gather_quantized(const QuantizedMatrix& source, std::span<const std::int32_t> rows,
                            const Tensor& out) override;
  void run_linear_quantized(const Tensor& x, const QuantizedMatrix& weight,
                            const Tensor& out) override;
  void run_rms_norm(const Tensor& x, const Tensor& weight, float eps, const Tensor& out) override;
  void run_apply_rope(const Tensor& x, const Tensor& cos, const Tensor& sin,
                      std::span<const std::int32_t> positions) override;
  void run_attention(const Tensor& q, const Tensor& k, const Tensor& v, const AttentionBatch& batch,
                     const Tensor& out) override;
  void run_gated_silu(const Tensor& gate, const Tensor& up, const Tensor& out) override;
  void run_add(const Tensor& target, const Tensor& value) override;

  ThreadPool pool_;
};

}  // namespace tensorforge::cpu
