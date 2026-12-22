#pragma once

#include <math.h>  // For expf and sqrtf in the global namespace, as in CUDA.

#include <algorithm>
#include <atomic>
#include <barrier>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

// Runs CUDA kernel source on the host: one std::thread per CUDA thread, one block at a time. It
// checks indexing and arithmetic without a GPU, and because __syncthreads() is a real barrier, a
// missing one is a data race that ThreadSanitizer reports. It says nothing about speed, and it is
// no substitute for running on a GPU, whose memory model and compiler differ.
//
// It supports the subset of CUDA that the kernels use. Kernels that call __syncthreads() must not
// return early on some threads only.
//
// The emulated kernels need internal linkage. In a CUDA build, nvcc gives the function that
// launches a kernel the same name, and the linker would silently merge the two.
#define __global__ static
#define __device__ static
// Blocks run one after another, so a static variable is shared by exactly the threads of a block.
#define __shared__ static

namespace tensorforge::cuda {

struct alignas(16) float4 {
  float x, y, z, w;
};

struct Index {
  unsigned x = 0;
  unsigned y = 0;
};
inline thread_local Index threadIdx;
inline thread_local Index blockIdx;

namespace emulation {

inline constexpr int kLanes = 32;

// A barrier that always sleeps while it waits.
class SleepingBarrier {
 public:
  explicit SleepingBarrier(int threads) : threads_(threads), missing_(threads) {}

  void arrive_and_wait() {
    std::unique_lock lock(mutex_);
    const unsigned phase = phase_;
    if (--missing_ == 0) {
      missing_ = threads_;
      ++phase_;
      lock.unlock();
      next_phase_.notify_all();
      return;
    }
    next_phase_.wait(lock, [&] { return phase_ != phase; });
  }

 private:
  std::mutex mutex_;
  std::condition_variable next_phase_;
  const int threads_;
  int missing_;
  unsigned phase_ = 0;
};

// There are many more threads than cores here. std::barrier copes well with that on Linux, but with
// it some of these tests took minutes on macOS.
#ifdef __APPLE__
using Barrier = SleepingBarrier;
#else
using Barrier = std::barrier<>;
#endif

struct Warp {
  Barrier barrier{kLanes};
  float values[2][kLanes] = {};  // Used in turn by successive shuffles.
};
inline thread_local unsigned shuffles = 0;
inline thread_local Barrier* block_barrier = nullptr;
inline thread_local Warp* warp = nullptr;
inline std::atomic<int> misaligned_loads = 0;

// Stands in for the <<<>>> syntax and returns when the kernel is done. `threads` must be a multiple
// of the warp size.
struct Launch {
  template <typename... Parameters, typename... Arguments>
  void operator()(unsigned blocks_x, unsigned blocks_y, int threads, void (*kernel)(Parameters...),
                  Arguments... arguments) const {
    Barrier barrier(threads);
    std::vector<std::unique_ptr<Warp>> warps;
    for (int i = 0; i < threads; i += kLanes) warps.push_back(std::make_unique<Warp>());
    std::vector<std::thread> workers;
    for (int i = 0; i < threads; ++i) {
      workers.emplace_back([&, i] {
        threadIdx = {static_cast<unsigned>(i), 0};
        block_barrier = &barrier;
        warp = warps[static_cast<std::size_t>(i / kLanes)].get();
        for (unsigned y = 0; y < blocks_y; ++y) {
          for (unsigned x = 0; x < blocks_x; ++x) {
            blockIdx = {x, y};
            kernel(arguments...);
            barrier.arrive_and_wait();
          }
        }
      });
    }
    for (std::thread& worker : workers) worker.join();
  }
};

}  // namespace emulation

inline void __syncthreads() { emulation::block_barrier->arrive_and_wait(); }

inline float __shfl_xor_sync(unsigned /*mask*/, float value, int distance) {
  emulation::Warp& warp = *emulation::warp;
  const int lane = static_cast<int>(threadIdx.x) % emulation::kLanes;
  // Everyone writes, waits, and reads. A second wait after reading is not needed: these slots are
  // only written again two shuffles later, and nobody gets past the next shuffle before all have
  // read.
  float* const values = warp.values[emulation::shuffles++ % 2];
  values[lane] = value;
  warp.barrier.arrive_and_wait();
  return values[lane ^ distance];
}

// A GPU faults on a misaligned 128-bit load. Here it is counted, so that a test can fail cleanly.
inline float4 load4(const float* address) {
  if (reinterpret_cast<std::uintptr_t>(address) % alignof(float4) != 0) {
    ++emulation::misaligned_loads;
  }
  float4 values;
  std::memcpy(&values, address, sizeof(values));
  return values;
}

}  // namespace tensorforge::cuda
