# CUDA backend

**Status: compiled, not yet run on a GPU.** The kernels build for the A10G (`sm_86`) with nvcc 12.9.
Their arithmetic and synchronization are tested on the host. No speed is known.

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

## How the kernels are tested without a GPU

`src/cuda/linear_kernels.h` contains only kernel code. `src/cuda/linear.cu` launches it, and
`tests/cuda_emulation.h` can run the same source on the host with one CPU thread per CUDA thread and a
real barrier for `__syncthreads()`.

| Finds | Does not find |
|---|---|
| Wrong indices and missing edge handling, against a double-precision product | Anything about speed |
| A missing `__syncthreads()`, as a data race under the `tsan` preset | Differences between the host's and the GPU's memory model or compiler |
| Out-of-bounds access, under the `asan` preset | Errors in the launch code, the allocator or the cuBLAS call |
| Misaligned 128-bit loads | |

As a check of the method, six faults were planted one at a time: two removed barriers, a wrong stride,
a wrong tile index, a missing edge check and an incomplete reduction. Each made the suite fail.

`tests/cuda_backend_test.cpp` covers the right-hand column. It runs in the `cuda` preset and skips
itself if there is no GPU.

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

- Only `linear` is implemented. The other operations throw, so the backend cannot run a model yet.
- F32 only, one GPU, one stream.
- Tile sizes and `dot`'s four rows per block are first guesses, to be tuned on hardware.
