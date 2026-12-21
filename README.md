# TensorForge

A transformer inference engine written from the kernels up in C++20, with CUDA kernels and an
adaptive scheduler to come. The math, the tokenizer and the file readers are implemented here. No
inference engine, BLAS or tensor library is linked.

**Status: early.** A CPU reference path loads pretrained weights and generates text. Its results
match Hugging Face Transformers, so it can serve as the oracle for the GPU kernels.

| Area | State |
|---|---|
| CPU kernels, KV cache, sampling, generation | Working and tested |
| Hugging Face weights and tokenizer (Llama architecture, byte-level BPE) | Working and tested |
| CUDA and Triton kernels | Planned |
| Iteration planner and scheduling simulator | Working and tested, on invented latency profiles only |
| Joint choice of batch size and kernels from measured latency | Research in progress, no hardware results |
| Batched execution, server, Python bindings, quantization | Planned |

## Quick start

Needs CMake 3.24, Ninja and a C++20 compiler (GCC 13, or a recent Clang or Xcode). GoogleTest is
downloaded if it is not installed.

```bash
brew install cmake ninja googletest                                   # macOS
sudo apt install cmake ninja-build g++ libgtest-dev                   # Ubuntu 24.04

cmake --preset release -G Ninja
cmake --build --preset release
ctest --preset release

tools/fetch_model.sh                                                  # about 270 MB
build/release/tensorforge-generate --model models/SmolLM2-135M-Instruct \
  --chat --prompt "What is gravity?"
```

`--help` lists the sampling options. `--profile` prints the time spent in each operation.

## How correctness is checked

- Each kernel is compared with the PyTorch or Transformers version of the same operation.
- A tiny Llama model with random weights is compared end to end: logits, greedy tokens, and the same
  sequence fed through the KV cache in different chunk sizes. The fixtures are committed, so this
  needs neither Python nor a download.
- The real checkpoint is compared on request, because its files are too large to commit:

```bash
python3 -m venv .venv && .venv/bin/pip install -r tools/requirements.txt
.venv/bin/python tools/make_model_reference.py models/SmolLM2-135M-Instruct
TENSORFORGE_MODEL_DIR=models/SmolLM2-135M-Instruct ctest --preset release -R ModelReference
```

On SmolLM2-135M-Instruct with five prompts of up to several hundred tokens, token ids and 32 greedy
tokens were identical, and the largest logit difference was 6.4e-5. With `--extended`, 20 more prompts
were identical for up to 256 greedy tokens each (2026-12-21, x86-64 Linux).

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): layers, data layout and current limits
- [docs/scheduling.md](docs/scheduling.md): the planner, the simulator and what it shows so far
- [LEARNING_NOTES.md](LEARNING_NOTES.md): the concepts behind the code, with exercises
- [docs/adr](docs/adr): design decisions
- [CHANGELOG.md](CHANGELOG.md)

## License

Apache-2.0. Model weights are downloaded separately and have their own license.
