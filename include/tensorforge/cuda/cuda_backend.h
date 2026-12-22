#pragma once

#include <memory>

#include "tensorforge/backend.h"

namespace tensorforge::cuda {

// Number of GPUs this process can use. Zero, not an error, if there is no driver.
int device_count();

// Runs on the first visible GPU, which CUDA_VISIBLE_DEVICES can choose. Operations are queued on
// one stream and return before the GPU has finished them.
//
// attention() supports head dimensions up to 256. The variants of linear() are:
//   tiled_64, tiled_32, tiled_128  shared-memory tiles of that many rows
//   dot                            one warp per weight row, for few input rows
//   naive                          one thread per output element, as a baseline
//   cublas                         NVIDIA's library, as the yardstick
class CudaBackend final : public Backend {
 public:
  CudaBackend();
  ~CudaBackend() override;

  DeviceType device() const override { return DeviceType::kCuda; }
  Tensor allocate(DType dtype, Shape shape) override;
  void synchronize() override;
  std::span<const std::string_view> variants(Op op) const override;

 private:
  class Stream;

  void run_copy_from_host(const Tensor& host, const Tensor& destination) override;
  void run_copy_to_host(const Tensor& source, const Tensor& host) override;
  void run_gather_rows(const Tensor& source, std::span<const std::int32_t> rows,
                       const Tensor& out) override;
  void run_scatter_rows(const Tensor& source, std::span<const std::int32_t> rows,
                        const Tensor& destination) override;
  void run_linear(const Tensor& x, const Tensor& weight, const Tensor& out) override;
  void run_rms_norm(const Tensor& x, const Tensor& weight, float eps, const Tensor& out) override;
  void run_apply_rope(const Tensor& x, const Tensor& cos, const Tensor& sin,
                      std::span<const std::int32_t> positions) override;
  void run_attention(const Tensor& q, const Tensor& k, const Tensor& v, const AttentionBatch& batch,
                     const Tensor& out) override;
  void run_gated_silu(const Tensor& gate, const Tensor& up, const Tensor& out) override;
  void run_add(const Tensor& target, const Tensor& value) override;

  // Copies indices to a temporary device tensor without waiting for the GPU.
  Tensor upload_indices(std::span<const std::int32_t> values);
  void copy_rows(bool scatter, const Tensor& source, std::span<const std::int32_t> rows,
                 const Tensor& out);

  std::shared_ptr<Stream> stream_;  // Shared with the tensors, which are freed on it.
};

}  // namespace tensorforge::cuda
