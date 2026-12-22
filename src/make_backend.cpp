#include "tensorforge/make_backend.h"

#include <string>

#include "tensorforge/cpu/cpu_backend.h"
#ifdef TENSORFORGE_HAS_CUDA
#include "tensorforge/cuda/cuda_backend.h"
#endif

namespace tensorforge {

std::unique_ptr<Backend> make_backend(std::string_view device, int threads) {
  if (device == "cpu") return std::make_unique<cpu::CpuBackend>(threads);
  if (device == "cuda") {
#ifdef TENSORFORGE_HAS_CUDA
    return std::make_unique<cuda::CudaBackend>();
#else
    throw Error("this build has no CUDA support, configure with -DTENSORFORGE_CUDA=ON");
#endif
  }
  throw Error("unknown device " + std::string(device) + ", expected cpu or cuda");
}

}  // namespace tensorforge
