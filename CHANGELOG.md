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
