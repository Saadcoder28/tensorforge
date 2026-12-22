#include "tensorforge/cuda/cuda_backend.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

#include "cuda/linear.h"

namespace tensorforge::cuda {
namespace {

void check_cuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw Error(std::string(what) + ": " + cudaGetErrorString(status));
}

void check_cublas(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw Error(std::string(what) + ": " + cublasGetStatusString(status));
  }
}

int to_int(std::int64_t value) {
  check(value <= std::numeric_limits<int>::max(), "cuda: a dimension does not fit in an int");
  return static_cast<int>(value);
}

[[noreturn]] void not_implemented(Op op) {
  throw Error(std::string("cuda: ") + op_name(op) + " is not implemented yet");
}

constexpr std::string_view kLinearVariants[] = {"tiled_64", "tiled_32", "tiled_128",
                                                "dot",      "naive",    "cublas"};
constexpr std::size_t kCublas = std::size(kLinearVariants) - 1;
static_assert(static_cast<std::size_t>(LinearKernel::kNaive) + 1 == kCublas,
              "LinearKernel must list the variants in the same order");

}  // namespace

int device_count() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

// The CUDA stream and the cuBLAS handle bound to it.
class CudaBackend::Stream {
 public:
  Stream() {
    check(device_count() > 0, "cuda: no usable GPU");
    // By default the pool returns its memory to the driver at every synchronization. Keeping it
    // makes the scratch tensors of each iteration nearly free to allocate.
    cudaMemPool_t pool = nullptr;
    std::uint64_t keep = std::numeric_limits<std::uint64_t>::max();
    check_cuda(cudaDeviceGetDefaultMemPool(&pool, 0), "cuda: memory pool");
    check_cuda(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep),
               "cuda: memory pool threshold");
    check_cuda(cudaStreamCreate(&stream_), "cuda: stream");
    try {
      check_cublas(cublasCreate(&cublas_), "cublas: create");
      check_cublas(cublasSetStream(cublas_, stream_), "cublas: stream");
    } catch (...) {
      release();
      throw;
    }
  }
  ~Stream() { release(); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;

  cudaStream_t get() const { return stream_; }
  cublasHandle_t cublas() const { return cublas_; }

 private:
  void release() {
    cudaStreamSynchronize(stream_);
    if (cublas_ != nullptr) cublasDestroy(cublas_);
    cudaStreamDestroy(stream_);
  }

  cudaStream_t stream_ = nullptr;
  cublasHandle_t cublas_ = nullptr;
};

CudaBackend::CudaBackend() : stream_(std::make_shared<Stream>()) {}
CudaBackend::~CudaBackend() = default;

Tensor CudaBackend::allocate(DType dtype, Shape shape) {
  const std::size_t bytes = static_cast<std::size_t>(element_count(shape)) * dtype_size(dtype);
  void* data = nullptr;
  if (bytes > 0) {
    check_cuda(cudaMallocAsync(&data, bytes, stream_->get()), "cuda: allocation");
  }
  // Freeing is queued too, so memory stays valid for kernels that were launched before.
  auto buffer =
      std::make_shared<Buffer>(data, bytes, DeviceType::kCuda, [stream = stream_](void* pointer) {
        if (pointer != nullptr) cudaFreeAsync(pointer, stream->get());
      });
  return {std::move(buffer), 0, dtype, std::move(shape)};
}

void CudaBackend::synchronize() {
  check_cuda(cudaStreamSynchronize(stream_->get()), "cuda: synchronize");
}

std::span<const std::string_view> CudaBackend::variants(Op op) const {
  static constexpr std::string_view kMissing[] = {"unimplemented"};
  if (op == Op::kLinear) return kLinearVariants;
  return kMissing;
}

void CudaBackend::run_copy_from_host(const Tensor& host, const Tensor& destination) {
  if (host.size() == 0) return;
  check_cuda(cudaMemcpyAsync(destination.raw(), host.raw(), host.bytes(), cudaMemcpyHostToDevice,
                             stream_->get()),
             "cuda: copy from host");
  synchronize();  // The caller may change or free the host memory next.
}

void CudaBackend::run_copy_to_host(const Tensor& source, const Tensor& host) {
  if (host.size() == 0) return;
  check_cuda(cudaMemcpyAsync(host.raw(), source.raw(), source.bytes(), cudaMemcpyDeviceToHost,
                             stream_->get()),
             "cuda: copy to host");
  synchronize();
}

void CudaBackend::run_linear(const Tensor& x, const Tensor& weight, const Tensor& out) {
  if (out.size() == 0) return;
  const LinearArguments arguments{.x = static_cast<const float*>(x.raw()),
                                  .w = static_cast<const float*>(weight.raw()),
                                  .out = static_cast<float*>(out.raw()),
                                  .rows = to_int(x.dim(0)),
                                  .in_dim = to_int(x.dim(1)),
                                  .out_dim = to_int(weight.dim(0))};
  const std::size_t variant = variant_index(Op::kLinear);
  if (variant != kCublas) {
    launch_linear(static_cast<LinearKernel>(variant), arguments, stream_->get());
    check_cuda(cudaGetLastError(), "cuda: linear");
    return;
  }
  // cuBLAS stores matrices by column, so our row-major matrices look transposed to it. It computes
  // transpose(out) = w * transpose(x), where both operands have in_dim as their leading dimension.
  const float one = 1.0f;
  const float zero = 0.0f;
  check_cublas(cublasSgemm(stream_->cublas(), CUBLAS_OP_T, CUBLAS_OP_N, arguments.out_dim,
                           arguments.rows, arguments.in_dim, &one, arguments.w, arguments.in_dim,
                           arguments.x, arguments.in_dim, &zero, arguments.out, arguments.out_dim),
               "cublas: sgemm");
}

void CudaBackend::run_gather_rows(const Tensor&, std::span<const std::int32_t>, const Tensor&) {
  not_implemented(Op::kGatherRows);
}
void CudaBackend::run_scatter_rows(const Tensor&, std::span<const std::int32_t>, const Tensor&) {
  not_implemented(Op::kScatterRows);
}
void CudaBackend::run_rms_norm(const Tensor&, const Tensor&, float, const Tensor&) {
  not_implemented(Op::kRmsNorm);
}
void CudaBackend::run_apply_rope(const Tensor&, const Tensor&, const Tensor&,
                                 std::span<const std::int32_t>) {
  not_implemented(Op::kRope);
}
void CudaBackend::run_attention(const Tensor&, const Tensor&, const Tensor&, const AttentionBatch&,
                                const Tensor&) {
  not_implemented(Op::kAttention);
}
void CudaBackend::run_gated_silu(const Tensor&, const Tensor&, const Tensor&) {
  not_implemented(Op::kGatedSilu);
}
void CudaBackend::run_add(const Tensor&, const Tensor&) { not_implemented(Op::kAdd); }

}  // namespace tensorforge::cuda
