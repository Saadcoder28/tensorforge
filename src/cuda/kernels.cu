#include "cuda/device.h"
#include "cuda/kernels.h"
#include "cuda/operations.h"

namespace tensorforge::cuda {
namespace {

struct StreamLaunch {
  cudaStream_t stream;

  template <typename... Parameters, typename... Arguments>
  void operator()(unsigned blocks_x, unsigned blocks_y, int threads, void (*kernel)(Parameters...),
                  Arguments... arguments) const {
    kernel<<<dim3(blocks_x, blocks_y), threads, 0, stream>>>(arguments...);
  }
};

}  // namespace

void KernelQueue::linear(LinearKernel kernel, const LinearArguments& arguments) const {
  launch_linear(StreamLaunch{stream_}, kernel, arguments);
}
void KernelQueue::copy_rows(const CopyRowsArguments& arguments) const {
  launch_copy_rows(StreamLaunch{stream_}, arguments);
}
void KernelQueue::gated_silu(const float* gate, const float* up, float* out,
                             std::int64_t size) const {
  launch_gated_silu(StreamLaunch{stream_}, gate, up, out, size);
}
void KernelQueue::add(float* target, const float* value, std::int64_t size) const {
  launch_add(StreamLaunch{stream_}, target, value, size);
}
void KernelQueue::rope(const RopeArguments& arguments) const {
  launch_rope(StreamLaunch{stream_}, arguments);
}
void KernelQueue::rms_norm(const RmsNormArguments& arguments) const {
  launch_rms_norm(StreamLaunch{stream_}, arguments);
}
void KernelQueue::attention(const AttentionArguments& arguments) const {
  launch_attention(StreamLaunch{stream_}, arguments);
}

}  // namespace tensorforge::cuda
