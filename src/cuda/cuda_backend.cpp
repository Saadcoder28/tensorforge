#include "tensorforge/cuda/cuda_backend.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

#include "cuda/kernels.h"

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

const float* input(const Tensor& tensor) { return static_cast<const float*>(tensor.raw()); }
float* output(const Tensor& tensor) { return static_cast<float*>(tensor.raw()); }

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

  // Queues a copy of host values that the caller may discard right away. They wait in pinned
  // memory, which the GPU reads by itself, so this only blocks when that memory is used up.
  void upload(std::span<const std::int32_t> values, void* destination) {
    if (values.size() > staging_size_ - staged_) {
      check_cuda(cudaStreamSynchronize(stream_), "cuda: staging");
      staged_ = 0;
      if (values.size() > staging_size_) {
        cudaFreeHost(staging_);
        staging_ = nullptr;
        staging_size_ = 0;
        const std::size_t size = std::max(values.size(), kMinStaging);
        void* memory = nullptr;
        check_cuda(cudaMallocHost(&memory, size * sizeof(std::int32_t)), "cuda: pinned memory");
        staging_ = static_cast<std::int32_t*>(memory);
        staging_size_ = size;
      }
    }
    std::int32_t* staged = staging_ + staged_;
    std::ranges::copy(values, staged);
    staged_ += values.size();
    check_cuda(
        cudaMemcpyAsync(destination, staged, values.size_bytes(), cudaMemcpyHostToDevice, stream_),
        "cuda: upload");
  }

 private:
  void release() {
    cudaStreamSynchronize(stream_);
    if (cublas_ != nullptr) cublasDestroy(cublas_);
    cudaStreamDestroy(stream_);
    cudaFreeHost(staging_);
  }

  static constexpr std::size_t kMinStaging = 1 << 20;

  cudaStream_t stream_ = nullptr;
  cublasHandle_t cublas_ = nullptr;
  std::int32_t* staging_ = nullptr;
  std::size_t staging_size_ = 0;
  std::size_t staged_ = 0;  // Values written since the last synchronization.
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
  // In the order of AttentionKernel.
  static constexpr std::string_view kAttention[] = {"mixed", "online", "tiled"};
  static constexpr std::string_view kOther[] = {"elementwise"};
  static constexpr std::string_view kRmsNorm[] = {"warp"};
  if (op == Op::kLinear) return kLinearVariants;
  if (op == Op::kAttention) return kAttention;
  if (op == Op::kRmsNorm) return kRmsNorm;
  return kOther;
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
  const LinearArguments arguments{.x = input(x),
                                  .w = input(weight),
                                  .out = output(out),
                                  .rows = to_int(x.dim(0)),
                                  .in_dim = to_int(x.dim(1)),
                                  .out_dim = to_int(weight.dim(0))};
  const std::size_t variant = variant_index(Op::kLinear);
  if (variant != kCublas) {
    KernelQueue(stream_->get()).linear(static_cast<LinearKernel>(variant), arguments);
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

Tensor CudaBackend::upload_indices(std::span<const std::int32_t> values) {
  Tensor indices = allocate(DType::kI32, {static_cast<std::int64_t>(values.size())});
  stream_->upload(values, indices.raw());
  return indices;
}

void CudaBackend::copy_rows(bool scatter, const Tensor& source, std::span<const std::int32_t> rows,
                            const Tensor& out) {
  const std::int64_t size = scatter ? source.size() : out.size();
  if (size == 0) return;
  const auto count = static_cast<std::int64_t>(rows.size());
  const Tensor indices = upload_indices(rows);
  KernelQueue(stream_->get())
      .copy_rows({.scatter = scatter,
                  .source = input(source),
                  .rows = static_cast<const int*>(indices.raw()),
                  .out = output(out),
                  .count = to_int(count),
                  .width = to_int(size / count)});
  check_cuda(cudaGetLastError(), "cuda: copy rows");
}

void CudaBackend::run_gather_rows(const Tensor& source, std::span<const std::int32_t> rows,
                                  const Tensor& out) {
  copy_rows(false, source, rows, out);
}

void CudaBackend::run_scatter_rows(const Tensor& source, std::span<const std::int32_t> rows,
                                   const Tensor& destination) {
  copy_rows(true, source, rows, destination);
}

void CudaBackend::run_rms_norm(const Tensor& x, const Tensor& weight, float eps,
                               const Tensor& out) {
  if (out.size() == 0) return;
  KernelQueue(stream_->get())
      .rms_norm({.x = input(x),
                 .weight = input(weight),
                 .out = output(out),
                 .rows = to_int(x.dim(0)),
                 .dim = to_int(x.dim(1)),
                 .eps = eps});
  check_cuda(cudaGetLastError(), "cuda: rms_norm");
}

void CudaBackend::run_apply_rope(const Tensor& x, const Tensor& cos, const Tensor& sin,
                                 std::span<const std::int32_t> positions) {
  if (x.size() == 0) return;
  const Tensor indices = upload_indices(positions);
  KernelQueue(stream_->get())
      .rope({.x = output(x),
             .cos = input(cos),
             .sin = input(sin),
             .positions = static_cast<const int*>(indices.raw()),
             .rows = to_int(x.dim(0)),
             .heads = to_int(x.dim(1)),
             .half = to_int(x.dim(2) / 2)});
  check_cuda(cudaGetLastError(), "cuda: rope");
}

void CudaBackend::run_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                const AttentionBatch& batch, const Tensor& out) {
  if (out.size() == 0) return;
  const AttentionLayout layout = attention_layout(
      static_cast<AttentionKernel>(variant_index(Op::kAttention)), batch, q.dim(2));
  const Tensor data = upload_indices(layout.data);
  KernelQueue(stream_->get())
      .attention({.q = input(q),
                  .k = input(k),
                  .v = input(v),
                  .out = output(out),
                  .layout = static_cast<const int*>(data.raw()),
                  .tiled = layout.tiled,
                  .online = layout.online,
                  .block_tokens = to_int(batch.block_tokens),
                  .heads = to_int(q.dim(1)),
                  .kv_heads = to_int(k.dim(1)),
                  .head_dim = to_int(q.dim(2))});
  check_cuda(cudaGetLastError(), "cuda: attention");
}

void CudaBackend::run_gated_silu(const Tensor& gate, const Tensor& up, const Tensor& out) {
  if (out.size() == 0) return;
  KernelQueue(stream_->get()).gated_silu(input(gate), input(up), output(out), out.size());
  check_cuda(cudaGetLastError(), "cuda: gated_silu");
}

void CudaBackend::run_add(const Tensor& target, const Tensor& value) {
  if (target.size() == 0) return;
  KernelQueue(stream_->get()).add(output(target), input(value), target.size());
  check_cuda(cudaGetLastError(), "cuda: add");
}

}  // namespace tensorforge::cuda
