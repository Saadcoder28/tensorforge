# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Tensor handles, a thread pool and a CMake build with sanitizer presets.
- CPU kernels: tiled linear layers, softmax, RMSNorm, RoPE, grouped-query attention, gated SiLU.
- `Backend` interface with run-time kernel selection and per-call timing, and its CPU backend.
- Readers for safetensors, `config.json` and byte-level BPE `tokenizer.json` files.
- Llama forward pass with a KV cache, chunked prefill and cache truncation.
- Greedy, temperature, top-k and top-p sampling with seeds that reproduce across platforms.
- `tensorforge-generate`, a streaming command-line generator.
- Reference tests against PyTorch and Transformers, and a GitHub Actions workflow.
- Iteration planner: a pure function from queue state and a latency model to a batch and a kernel,
  with fixed-budget, deadline and joint policies.
- Scheduling simulator with open-loop workloads, and `tensorforge-simulate` to compare policies.
- Paged KV cache: a block pool shared by all sequences, with ownership tracked per sequence.
- Forward passes over batches that mix prefill and decoding.
- `Engine`: continuous batching with admission control, backpressure, cancellation and streaming.
- `tensorforge-bench`, which measures throughput against concurrency.
- Prefix cache: requests that start with the same tokens share cache blocks, with least recently used
  eviction. `tensorforge-bench --shared-tokens` measures it.
- CUDA backend with every operation the model needs, and five matrix kernels and cuBLAS as run-time
  variants. Not yet run on a GPU.
- `--device` option for `tensorforge-generate` and `tensorforge-bench`.
- Host emulation that runs CUDA kernel source in the test suite, including under the sanitizers.
- `tensorforge-profile`, which times matrix kernels on a model's shapes, and
  `tensorforge-simulate --profile-file`, which replays the scheduling comparison with the result.
- `tools/gpu_session.sh`, which runs everything that needs a GPU in one go, and attention timings in
  `tensorforge-profile`.
- `tools/install_cuda_toolkit.sh` and a CI job that builds the CUDA backend without a GPU.
- `tensorforge-serve`: an HTTP server with OpenAI-compatible completions and chats, streaming,
  cancellation when a client disconnects, load limits and Prometheus metrics.
- BF16 matrices are used as they are on the CPU, with half the memory and bit-identical results.
  `--weights f32` widens them when loading instead.
- INT8 and INT4 weights on the CPU, quantized while loading, and `tensorforge-perplexity` to measure what
  they cost.
- Triton versions of the matrix product, attention and RMSNorm kernels, with a benchmark that writes the
  same format as `tensorforge-profile`.
- Speculative decoding for single requests, with guesses from repeated text or from a smaller model.
- Roadmap, benchmark record, research plan with stopping rules, interview questions and an outline of the
  technical report.

### Changed

- `LlamaModel::forward` takes a `SequenceCache` from a `KvBlockPool` instead of a `KvCache`.
- `Backend` gains `gather_rows` and `scatter_rows` in place of `embed`. RoPE takes a position per row,
  and attention takes a batch description.
- Tiled CUDA attention for prompts, which shares keys and values between 32 query rows.
- `tensorforge-load`, which measures latency and goodput of a server under open-loop traffic.
- Stop strings in the server. A stream never shows part of one.
- Python bindings: batched generation, streaming and chats.
