#pragma once

#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

#include "cuda/kernels.h"
#include "cuda/linear_kernels.h"
#include "cuda/transformer_kernels.h"
#include "tensorforge/attention_batch.h"
#include "tensorforge/error.h"

// Chooses the kernel, the number of thread blocks and the block size for each operation, on the
// host. `launch(blocks_x, blocks_y, threads, kernel, arguments...)` starts a kernel: on a GPU in
// kernels.cu, and in the host emulation in the tests. All sizes must be positive.
namespace tensorforge::cuda {

inline unsigned block_count(std::int64_t size, int per_block) {
  return static_cast<unsigned>((size + per_block - 1) / per_block);
}

inline bool can_load_vectors(const LinearArguments& a) {
  const auto aligned = [](const float* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; };
  return a.in_dim % 4 == 0 && aligned(a.x) && aligned(a.w);
}

// Calls function(true_type or false_type), so that the choice can be a template argument.
template <typename Function>
void with_constant(bool value, const Function& function) {
  if (value) {
    function(std::true_type{});
  } else {
    function(std::false_type{});
  }
}

template <int kRows, int kColumns, typename Launch>
void launch_tiled(const Launch& launch, const LinearArguments& a) {
  with_constant(can_load_vectors(a), [&](auto vector) {
    launch(block_count(a.out_dim, kColumns), block_count(a.rows, kRows),
           kTiledThreads<kRows, kColumns>, linear_tiled<kRows, kColumns, decltype(vector)::value>,
           a.x, a.w, a.out, a.rows, a.in_dim, a.out_dim);
  });
}

template <typename Launch>
void launch_linear(const Launch& launch, LinearKernel kernel, const LinearArguments& a) {
  switch (kernel) {
    case LinearKernel::kTiled64:
      return launch_tiled<64, 128>(launch, a);
    case LinearKernel::kTiled32:
      return launch_tiled<32, 128>(launch, a);
    case LinearKernel::kTiled128:
      return launch_tiled<128, 128>(launch, a);
    case LinearKernel::kDot:
      return with_constant(can_load_vectors(a), [&](auto vector) {
        launch(block_count(a.out_dim, kDotWarps), block_count(a.rows, kDotRows), kDotThreads,
               linear_dot<decltype(vector)::value>, a.x, a.w, a.out, a.rows, a.in_dim, a.out_dim);
      });
    case LinearKernel::kNaive:
      return launch(block_count(static_cast<std::int64_t>(a.rows) * a.out_dim, kNaiveThreads), 1u,
                    kNaiveThreads, linear_naive, a.x, a.w, a.out, a.rows, a.in_dim, a.out_dim);
  }
}

template <typename Launch>
void launch_copy_rows(const Launch& launch, const CopyRowsArguments& a) {
  with_constant(a.scatter, [&](auto scatter) {
    launch(block_count(static_cast<std::int64_t>(a.count) * a.width, kElementThreads), 1u,
           kElementThreads, copy_rows<decltype(scatter)::value>, a.source, a.rows, a.out, a.count,
           a.width);
  });
}

template <typename Launch>
void launch_gated_silu(const Launch& launch, const float* gate, const float* up, float* out,
                       std::int64_t size) {
  launch(block_count(size, kElementThreads), 1u, kElementThreads, gated_silu, gate, up, out, size);
}

template <typename Launch>
void launch_add(const Launch& launch, float* target, const float* value, std::int64_t size) {
  launch(block_count(size, kElementThreads), 1u, kElementThreads, add, target, value, size);
}

template <typename Launch>
void launch_rope(const Launch& launch, const RopeArguments& a) {
  launch(block_count(static_cast<std::int64_t>(a.rows) * a.heads * a.half, kElementThreads), 1u,
         kElementThreads, apply_rope, a.x, a.cos, a.sin, a.positions, a.rows, a.heads, a.half);
}

template <typename Launch>
void launch_rms_norm(const Launch& launch, const RmsNormArguments& a) {
  launch(block_count(a.rows, kNormWarps), 1u, kNormThreads, rms_norm, a.x, a.weight, a.out, a.rows,
         a.dim, a.eps);
}

template <typename Launch>
void launch_attention(const Launch& launch, const AttentionArguments& a) {
  check(a.head_dim <= kMaxHeadDim, "cuda: attention supports head dimensions up to 256");
  static_assert(sizeof(AttentionTile) == 4 * sizeof(int) && alignof(AttentionTile) == alignof(int));
  const auto* tiled = reinterpret_cast<const AttentionTile*>(a.layout);
  const AttentionTile* online = tiled + a.tiled;
  const int* blocks = reinterpret_cast<const int*>(online + a.online);
  // The kernels write different rows, so on a GPU their order does not matter.
  if (a.tiled > 0) {
    with_constant(a.head_dim <= 64, [&](auto small) {
      launch(block_count(static_cast<std::int64_t>(a.tiled) * a.heads, 1), 1u,
             kAttentionTileThreads, attention_tiled < decltype(small)::value ? 64 : 128 >, a.q, a.k,
             a.v, a.out, tiled, blocks, a.block_tokens, a.heads, a.kv_heads, a.head_dim);
    });
  }
  if (a.online > 0) {
    launch(block_count(static_cast<std::int64_t>(a.online) * a.heads, 1), 1u, kAttentionThreads,
           attention_online, a.q, a.k, a.v, a.out, online, blocks, a.block_tokens, a.heads,
           a.kv_heads, a.head_dim);
  }
}

}  // namespace tensorforge::cuda
