# CUDA backend

**Status: GPU execution and correctness are unverified.** No part of this backend has ever run on a GPU.

| Claim | Evidence |
|---|---|
| The kernels compile for `sm_86` (A10, A10G) | nvcc 12.9, in CI |
| The kernel source computes the right results | Run on the CPU in an emulation, against the CPU backend and Transformers |
| The compiled kernels compute the right results on a GPU | **None** |
| Allocation, copies, streams, pinned memory and the cuBLAS call work | **None** |
| Any speed, or any advantage of one kernel over another | **None** |

The [first session on a GPU](#first-session-on-a-gpu) fills the last three rows. Until its first step has
passed, do not rely on output from `--device cuda`.

## Matrix kernels

`linear` computes `out[rows, out] = x[rows, in] * transpose(w[out, in])`. Both operands are contiguous
along the summed dimension. Six variants can be chosen at run time:

| Variant | Idea | Expected to suit |
|---|---|---|
| `naive` | One thread per output element, all reads from global memory | Nothing. It is the baseline. |
| `dot` | One warp per weight row. Its 32 threads split the row and combine partial sums with shuffles. | A few rows, as in decoding |
| `tiled_32`, `tiled_64`, `tiled_128` | A block copies tiles of `x` and `w` to shared memory. Each thread keeps an 8 x 8 output tile in registers. | Many rows, as in prefill |
| `cublas` | `cublasSgemm` | The yardstick |

`tiled_N` always does the work of a multiple of N rows, so its run time should be a staircase in the
batch size. `dot` should grow in steps of 4 rows. Where these curves cross is what the scheduling
research depends on. The "expected" column is a hypothesis until it is measured.

Compiler output confirms these parts of the design for `sm_86`: tiled kernels do 64 fused
multiply-adds per four 128-bit shared-memory loads, use 10 to 16 KB of shared memory, and fit in 127
registers or fewer.

## Other kernels

| Operation | Kernel |
|---|---|
| `attention`, `online` | For decoding. One block per query row and head. Eight warps share out the visible positions, each keeps a running softmax, and the block combines the eight results. |
| `attention`, `tiled` | For prompts. One block per 32 query rows of a sequence and head, with 64 threads. It copies 32 keys at a time to shared memory, computes 32 x 32 scores in 4 x 4 register tiles, then does the same with the values. |
| `rms_norm` | One warp per row, reduced with shuffles |
| `apply_rope`, `gated_silu`, `add`, `gather_rows`, `scatter_rows` | One thread per element or pair |

Neither attention kernel stores a score matrix, which is the idea of FlashAttention, and both read the
paged cache through a block list. `tiled` reads each key and value from global memory once per 32 query
rows instead of once per row. The default variant, `mixed`, uses it for runs of at least 8 rows and for
head dimensions up to 128, and `online` for the rest. The limit of 8 rows is a guess to be measured.

The compiler reports 21 KB of shared memory and 96 registers for `tiled` with head dimensions up to 64,
and 37 KB and 128 registers up to 128, without spilling. A first version indexed its running sums with a
variable, which put them in a stack frame in slow memory. Loops of fixed length fixed that.

Row indices, positions and block lists change on every call. They are copied to pinned memory and sent
from there, so a call does not wait for the GPU.

## How the kernels are tested without a GPU

The `*_kernels.h` files in `src/cuda` contain only kernel code, and `operations.h` chooses the kernel,
grid and block size. Neither knows how a kernel is started. `kernels.cu` starts them on a GPU, and
`tests/cuda_emulation.h` can run the same source on the host with one CPU thread per CUDA thread and a
real barrier for `__syncthreads()`.

| Finds | Does not find |
|---|---|
| Wrong indices and missing edge handling, against the CPU kernels | Anything about speed |
| A missing `__syncthreads()`, as a data race under the `tsan` preset | Differences between the host's and the GPU's memory model or compiler |
| Out-of-bounds access, under the `asan` preset | Errors in `CudaBackend`: allocation, copies, pinned memory, the cuBLAS call |
| Misaligned 128-bit loads | |
| Wrong grids and block sizes | |

A model with random weights also runs through the emulated kernels, and its logits match Transformers
within the tolerance used for the CPU backend.

As a check of the method, 26 faults were planted one at a time, among them seven removed barriers, wrong
tile, head and block indices, and errors in the running softmax. Each made the suite fail.

`tests/cuda_backend_test.cpp` covers the right-hand column. It runs the same checks on the real
backend in the `cuda` preset, and skips itself if there is no GPU.

## Building

The build needs the CUDA toolkit but no GPU. On Linux x86-64, a script installs the needed parts:

```bash
tools/install_cuda_toolkit.sh ~/cuda-12.9
export PATH=~/cuda-12.9/bin:$PATH
cmake --preset cuda -G Ninja
cmake --build --preset cuda
```

For a GPU generation other than Ampere, add `-DCMAKE_CUDA_ARCHITECTURES=89` or similar.

## First session on a GPU

In this order, because each step decides whether the next is worth paying for:

1. **Correctness.** `ctest --preset cuda`. No test whose name contains `Cuda` may be skipped or fail.
2. **Timings.** The tool needs only a model's `config.json`:

   ```bash
   build/cuda/tensorforge-profile --device cuda --model models/SmolLM2-135M-Instruct > a10g.csv
   ```

3. **Kernel quality.** The best tiled variant should reach at least 60 percent of cuBLAS on large
   batches. If it does not, fix that first: a weak kernel would make the choice between kernels look
   more valuable than it is.
4. **Headroom.** Replay the scheduling comparison with the measured table. Set the arrival rates and
   latency targets to the speed of the device, so that the highest rates overload it:

   ```bash
   build/cuda/tensorforge-simulate --profile-file a10g.csv --rates ... --itl-target ...
   ```

   The table covers matrix products only. Attention and everything else take the same time whichever
   matrix kernel runs, so leaving them out exaggerates the gain from choosing. If the oracle does not
   beat the best fixed budget by 10 percent even here, the research direction stops.

## Limits

- Head dimensions up to 256, and up to 128 for tiled attention.
- F32 only, one GPU, one stream.
- The switch between the attention kernels, tile sizes and `dot`'s four rows per block are first
  guesses, to be tuned on hardware.
