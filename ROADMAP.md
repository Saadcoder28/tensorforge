# Roadmap

What exists, what comes next and what has to be true before each step starts. **Tested** means covered by
the automated suite. **Unverified** means written, but never run on a GPU. The current state of each part
is in the [README](README.md#project-status), and finished work is in the [changelog](CHANGELOG.md).

## Phases

| Phase | State | Gate to pass |
|---|---|---|
| 1. CPU reference | Done | Greedy output matches Transformers for 256 tokens on 20 prompts. Passed on 2026-12-21. |
| 2. CUDA backend | Unverified | Every kernel within its error bound of the CPU version, on a GPU. The best custom matrix kernel reaches at least 60 percent of cuBLAS on large batches. |
| 3. Serving | Done on the CPU | An hour of random arrivals and cancellations leaks no cache blocks. **Not run yet at that length.** |
| 4. Headroom test | Waits for GPU timings | A scheduler with perfect knowledge beats the best baseline by at least 10 percent goodput |
| 5. Experiment | Not started | Hypothesis confirmed or rejected with at least five runs per point and confidence intervals |

The thresholds are choices made before measuring, not predictions. [RESEARCH.md](RESEARCH.md) explains
phases 4 and 5.

## Next

1. **First GPU session.** Correctness, kernel timings and hardware counters, with
   [`tools/gpu_session.sh`](docs/gpu.md#first-session-on-a-gpu). Fix whatever it finds.
2. **Judge the kernels** against the 60 percent gate. Tune the tile sizes and the switch between attention
   kernels, which are guesses today.
3. **Headroom test** with the measured table, in the simulator. It decides between the two branches below.

| If the headroom is | Then |
|---|---|
| At least 10 percent | Drive the engine with the joint policy on the GPU and run the experiment |
| Less | Record the negative result, and turn to choosing between eviction, offloading, lower precision and recomputation when cache memory runs out |

## Later

In rough order of value. None of this exists yet.

- BF16 and tensor cores in the CUDA matrix kernels. They compute in F32 today, which leaves the fastest
  part of the GPU unused.
- A comparison with vLLM on the same GPU, model and requests.
- CUDA Graphs, or other ways to cut the cost of starting many small kernels.
- INT8 and INT4 kernels for CUDA.
- Speculative decoding in the server, for several requests at once.
- Preemption, so that admission need not reserve the longest possible output.
- Larger models: sharded checkpoints and RoPE scaling.
- Several GPUs.

## Not planned

Training, architectures other than Llama's, Windows, and TLS or accounts in the server, which belong in a
proxy in front of it.
