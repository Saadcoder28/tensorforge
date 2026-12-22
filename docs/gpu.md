# CUDA backend

**Status: GPU execution and correctness are unverified.** No part of this backend has ever run on a GPU.

| Claim | Evidence |
|---|---|
| The kernels compile for `sm_86` (A10, A10G) and `sm_89` (RTX 6000 Ada, L40S, RTX 4090) | nvcc 12.9, in CI. `sm_89` also with nvcc 13.0 |
| The kernel source computes the right results | Run on the CPU in an emulation, against the CPU backend and Transformers |
| The compiled kernels compute the right results on a GPU | **None** |
| Allocation, copies, streams, pinned memory and the cuBLAS call work | **None** |
| Any speed, or any advantage of one kernel over another | **None** |

The [first session on a GPU](#first-session-on-a-gpu) fills the last three rows. Until its correctness
steps have passed, do not rely on output from `--device cuda`.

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

`tools/gpu_session.sh` does everything that needs the GPU in one run. On a fresh Ubuntu 24.04 machine
with an NVIDIA driver and CUDA 12.9 or 13:

```bash
sudo apt-get update && sudo apt-get install -y git curl cmake ninja-build g++ libgtest-dev tmux
git clone https://github.com/saadcoder28/tensorforge.git && cd tensorforge
tmux new -s gpu tools/gpu_session.sh    # tmux keeps it running if the connection drops
```

It asks the driver for the GPU's architecture and compiles for that. The steps run in this order,
because each decides whether the next is worth paying for:

| Step | At most | Result |
|---|---|---|
| Build, download of the model | 21 min | |
| Every kernel against the CPU backend | 10 min | `kernels.xml`. **The session ends here if a test fails or is skipped** |
| SmolLM2-135M with all 18 pairs of kernels against the CPU backend | 10 min | `model.xml`. The same applies |
| Matrix kernels, on the shapes of SmolLM2-135M and of Llama 3.2 1B | 20 min | `linear.csv`, `linear-large.csv` |
| Attention kernels, for decoding batches and prompt chunks | 8 min | `attention.csv` |
| Throughput against concurrency, time per operation | 11 min | `throughput.csv`, `operations.log` |
| Hardware counters of every kernel, with Nsight Compute | 20 min | `counters-*.ncu-rep` and `.csv` |

The limits stop a step that hangs, so they add up to more than a normal run takes. No step starts if it
could pass `--minutes` (default 100). Everything is written to `results/<time>-<GPU>/` as it is
measured, with a line per step in `steps.tsv` and clocks, power and temperature per second in
`gpu.csv`. `--out` with the directory of an interrupted run continues it.

The script never stops or deletes the machine. Set that up separately, before starting it.

`tools/gpu_session.sh --rehearse` runs the same steps without a GPU on a tiny model. CI does this, so
that a mistake in the script does not cost GPU time. It leaves out the download and the counters.

### Afterwards, on any machine

1. **Kernel quality.** The best tiled variant should reach at least 60 percent of cuBLAS on large
   batches. If it does not, fix that first: a weak kernel would make the choice between kernels look
   more valuable than it is.
2. **Headroom.** Replay the scheduling comparison with the measured table. Set the arrival rates and
   latency targets to the speed of the device, so that the highest rates overload it:

   ```bash
   build/release/tensorforge-simulate --profile-file linear.csv --rates ... --itl-target ...
   ```

   The table covers matrix products only. Attention and everything else take the same time whichever
   matrix kernel runs, so leaving them out exaggerates the gain from choosing. If the oracle does not
   beat the best fixed budget by 10 percent even here, the research direction stops.

## Triton kernels

`triton_kernels/kernels.py` has the matrix product, attention and RMSNorm in
[Triton](https://triton-lang.org/), where a kernel is written per tile and the compiler places it in
shared memory and divides it among threads. The comparison with the CUDA kernels should show what that
control is worth, and two things that the CUDA kernels do not have yet:

| Precision | Multiplication | Compiled for `sm_89` to |
|---|---|---|
| `ieee` | F32, as in the CUDA kernels | 1024 `fma` instructions per block |
| `tf32` | Inputs rounded to 19 bits | 32 `mma` instructions, which run on tensor cores |
| `bf16` | Inputs rounded to 16 bits | 16 `mma` instructions |

SmolLM2's weights are BF16 already, so `bf16` only rounds the activations.

**Evidence so far.** The results agree with PyTorch in Triton's interpreter, which runs on the CPU and
cannot check `bf16` products or the rounding of `tf32`. All kernels compile for `sm_89`. None has run on
a GPU. Without a GPU:

```bash
cd triton_kernels && pip install -r requirements.txt
TRITON_INTERPRET=1 python -m pytest
python compile_kernels.py 89
```

On a GPU, after `tools/gpu_session.sh` and only if its time allows. The packages are about 3 GB, so this
takes a few minutes before anything runs:

```bash
sudo apt-get install -y python3-venv
python3 -m venv /tmp/triton && . /tmp/triton/bin/activate && cd triton_kernels
pip install -r requirements.txt
python -m pytest                 # Every test must pass, and none may be skipped
python benchmark.py ../models/SmolLM2-135M-Instruct > ../results/triton-linear.csv
python benchmark.py ../models/SmolLM2-135M-Instruct --op attention > ../results/triton-attention.csv
```

The `torch` rows call cuBLAS, as `cublas` does in `tensorforge-profile`. If those two differ by much, the
programs measure differently, and the other rows cannot be compared either.

## Limits

- Head dimensions up to 256, and up to 128 for tiled attention.
- F32 only, one GPU, one stream.
- The switch between the attention kernels, tile sizes and `dot`'s four rows per block are first
  guesses, to be tuned on hardware.
