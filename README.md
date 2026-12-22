# TensorForge

[![CI](https://github.com/saadcoder28/tensorforge/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/saadcoder28/tensorforge/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)
![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20macOS-lightgrey.svg)

TensorForge is a transformer inference engine written from the kernels up in C++20. It loads
pretrained Llama-architecture weights and generates text using its own kernels, KV cache, tokenizer
and file readers. It links no inference engine, BLAS or tensor library.

The project is building toward GPU serving in which the scheduler chooses the batch and the kernels
together, from measured latency. Today it runs on the CPU. That path matches Hugging Face
Transformers and will be the reference that the CUDA kernels are tested against.

> **Status: early development.** The CPU path works and is tested, from the kernels to an HTTP server
> with continuous batching. Latency-aware scheduling policies run in simulation.
>
> **GPU execution and correctness are unverified.** The CUDA backend compiles, and its kernel source is
> tested on the CPU, but no part of it has ever run on a GPU. Use `--device cpu` for results you rely on.
> See [Project status](#project-status).

**Contents:**
[Status](#project-status) ·
[Quick start](#quick-start) ·
[Command line](#command-line) ·
[C++ API](#c-api) ·
[Python](#python) ·
[Models](#supported-models) ·
[Architecture](#architecture) ·
[Correctness](#correctness) ·
[Performance](#performance) ·
[Research](#research-direction) ·
[Roadmap](#roadmap) ·
[Development](#development)

## Project status

| Area | State | Details |
|---|---|---|
| CPU kernels | Tested | Tiled SIMD linear layers, softmax, RMSNorm, RoPE, grouped-query attention, gated SiLU |
| Model execution | Tested | Llama forward pass over batches that mix prefill and decoding, paged KV cache |
| Continuous batching | Tested | Admission control, backpressure, cancellation and per-request streaming |
| Prefix cache | Tested | Requests that start with the same tokens share cache blocks. Least recently used prefixes are evicted. |
| Generation | Tested | Greedy, temperature, top-k and top-p sampling, reproducible seeds, streaming, cancellation |
| HTTP server | Tested | OpenAI-compatible completions and chats, streaming, cancellation on disconnect, load limits, Prometheus metrics |
| Python bindings | Tested | Batched generation, streaming and chats. Requests of several threads share batches. |
| Load generator | Tested | Poisson arrivals, latency percentiles and goodput, as in the simulator |
| Checkpoint loading | Tested | Memory-mapped safetensors in F32, F16 and BF16. The CPU backend computes with BF16 weights directly |
| Tokenizer | Tested | Byte-level BPE read from a Hugging Face `tokenizer.json` |
| Instrumentation | Tested | Run-time kernel selection and a timing event for every kernel call |
| Iteration planner and workload simulator | Tested | Drives the engine with a fixed token budget by default. Policies compared on invented latency profiles only. |
| CUDA backend | Experimental | Every operation of the model, with five matrix kernels and cuBLAS. Compiled, and checked by running the kernel source on the CPU. **Never run on a GPU, so execution, correctness and speed there are unverified.** See [docs/gpu.md](docs/gpu.md) |
| Kernel profiler | Tested on the CPU | Times every matrix and attention kernel on a model's shapes and feeds the simulator |
| INT8 and INT4 weights | Tested on the CPU | Groups of 32 weights share a scale. INT4 costs a small model much accuracy, see [Performance](#performance). No CUDA kernels yet |
| Speculative decoding | Tested on the CPU | In `tensorforge-generate`, for one request at a time. Not in the server yet |
| GPU session script | Rehearsed without a GPU | Build, correctness, timings and hardware counters in one run |
| Triton kernels | Interpreted and compiled, never run on a GPU | Matrix products in F32, TF32 and BF16, attention and RMSNorm, to compare with the CUDA kernels |
| Joint batch and kernel selection | Research | Simulated only, no hardware results. See [Research direction](#research-direction) |

"Tested" means covered by the automated suite that CI runs on Linux and macOS.

## Quick start

### Requirements

- Linux or macOS on a little-endian 64-bit machine
- CMake 3.24 or newer, and Ninja
- A C++20 compiler. CI uses GCC 13, Clang 18 and Apple Clang.
- About 270 MB of disk space for the example model

GoogleTest is downloaded at configure time if it is not installed. Python is needed only for
the Python package and to regenerate reference data.

```bash
brew install cmake ninja googletest                    # macOS, with the Xcode command line tools
sudo apt install cmake ninja-build g++ libgtest-dev    # Ubuntu 24.04
```

### Build and test

```bash
git clone https://github.com/saadcoder28/tensorforge.git
cd tensorforge
cmake --preset release -G Ninja
cmake --build --preset release
ctest --preset release
```

### Generate text

The script downloads a pinned revision of
[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and verifies its
SHA-256 checksums.

```bash
tools/fetch_model.sh
build/release/tensorforge-generate --model models/SmolLM2-135M-Instruct \
  --chat --prompt "What is gravity?" --max-new-tokens 64 --profile
```

Output on a 4-thread cloud VM:

```text
Gravity is a fundamental force of nature that attracts objects with mass towards each other. It is a
result of the interaction between mass, energy, and space itself. [...]

prompt 34 tokens, generated 64 tokens, finish max_new_tokens, device cpu
time to first token 79.9 ms, decode 46.5 tokens/s
  gather_rows     0.1 ms
  linear       1247.6 ms
  rms_norm        2.8 ms
  rope            1.2 ms
  attention     108.6 ms
  gated_silu     16.0 ms
  add             1.5 ms
```

Generated text goes to stdout and statistics go to stderr, so the output can be piped.

### Serve

```bash
build/release/tensorforge-serve --model models/SmolLM2-135M-Instruct
```

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "What is gravity?"}], "stream": true}'
```

OpenAI's client libraries work too, with `http://127.0.0.1:8080/v1` as the base URL and any API key.

## Command line

`tensorforge-generate --model DIR --prompt TEXT [options]`

| Option | Default | Meaning |
|---|---|---|
| `--model DIR` | required | Directory with `config.json`, `tokenizer.json` and `model.safetensors` |
| `--prompt TEXT` | required | Prompt text. Control tokens in it are treated as plain text. |
| `--chat` | off | Wrap the prompt in the ChatML format used by SmolLM2-Instruct |
| `--system TEXT` | SmolLM2's own | System message for `--chat` |
| `--max-new-tokens N` | 128 | Upper limit on generated tokens |
| `--temperature T` | 0 | 0 always picks the most likely token |
| `--top-k K` | 0 | Sample from the K most likely tokens. 0 turns it off. |
| `--top-p P` | 1 | Sample from the smallest set with probability P. 1 turns it off. |
| `--seed S` | 0 | Random seed for sampling |
| `--prefill-chunk N` | 0 | Prompt tokens per forward pass. 0 runs the whole prompt at once. |
| `--device NAME` | cpu | `cpu`, or `cuda` in a build with the CUDA backend, which is unverified |
| `--threads N` | 0 | CPU thread count. 0 uses every hardware thread. |
| `--ignore-eos` | off | Continue after an end-of-sequence token |
| `--weights` | `compact` | `compact` keeps BF16 matrices. `f32` widens them, `int8` and `int4` quantize them while loading. |
| `--speculate` | `off` | `lookup` guesses the next tokens from repetitions in the text and checks several at once. The output stays the same. |
| `--draft-model DIR` | | Lets a smaller model with the same vocabulary guess instead |
| `--max-draft N` | 8 | Most guesses per step |
| `--profile` | off | Print the time spent in each operation |
| `--help` | | Print usage |

`tensorforge-serve --model DIR [options]`

| Option | Default | Meaning |
|---|---|---|
| `--address A` | 127.0.0.1 | IPv4 address to listen on |
| `--port N` | 8080 | Port. 0 picks a free one. |
| `--name NAME` | name of `DIR` | Model name in responses |
| `--cache-tokens N` | 16384 | Size of the KV cache in tokens, shared by all requests |
| `--max-running N` | 32 | Requests in a batch |
| `--max-queued N` | 256 | Waiting requests, after which new ones get status 503 |
| `--token-budget N` | 256 | Rows per iteration |
| `--no-prefix-cache` | off | Do not reuse the work of earlier prompts |
| `--device`, `--threads` | | As above |

| Endpoint | |
|---|---|
| `POST /v1/completions` | `prompt` is a string or a list of token ids |
| `POST /v1/chat/completions` | `messages` with text content, formatted as ChatML |
| `GET /v1/models`, `/health`, `/metrics` | Metrics are in the Prometheus text format |

Supported parameters are `max_tokens`, `max_completion_tokens` (chats), `temperature`, `top_p`, `seed`,
`stop`, `stream` and `stream_options.include_usage`, plus `top_k` and `ignore_eos` as extensions. Log
probabilities, penalties, tools and several choices are not implemented, and requests that use them
get status 400.

The server has no authentication and no TLS. Put a proxy in front before listening on a network. With
the prefix cache on, response times can show one user whether another recently sent the same prefix.

## C++ API

The engine is a static library. A project that contains TensorForge as a subdirectory can link it:

```cmake
set(CMAKE_CXX_STANDARD 20)  # The public headers need C++20.
add_subdirectory(tensorforge)
target_link_libraries(app PRIVATE tensorforge)
```

```cpp
#include <filesystem>
#include <iostream>

#include "tensorforge/cpu/cpu_backend.h"
#include "tensorforge/generator.h"
#include "tensorforge/llama.h"
#include "tensorforge/tokenizer.h"

int main() {
  using namespace tensorforge;
  const std::filesystem::path directory = "models/SmolLM2-135M-Instruct";

  cpu::CpuBackend backend;  // One thread per hardware thread.
  const Tokenizer tokenizer(directory / "tokenizer.json");
  const LlamaModel model = LlamaModel::load(directory, backend);

  GenerationOptions options;
  options.max_new_tokens = 64;
  options.sampling = {.temperature = 0.7f, .top_p = 0.9f, .seed = 42};

  StreamDecoder decoder(tokenizer);  // Never emits part of a UTF-8 character.
  const auto prompt = tokenizer.encode("The capital of France is", ControlTokens::kAsText);
  generate(model, prompt, options, [&](TokenId token) {
    std::cout << decoder.push(token) << std::flush;
    return true;  // Return false to cancel.
  });
  std::cout << decoder.finish() << "\n";
}
```

`Engine` in `tensorforge/engine.h` runs many requests at once. Call `submit` from any thread and `step`
from one.

`Backend::set_observer` reports the operation, kernel variant, sizes and duration of every kernel
call. `Backend::select_variant` switches kernels at run time. Bad input, malformed files and
unsupported models throw `tensorforge::Error`.

The API is unstable until the first tagged release.

## Python

```bash
pip install .  # In the repository. Compiles the engine, which needs a C++20 compiler.
```

```python
import tensorforge

llm = tensorforge.LLM("models/SmolLM2-135M-Instruct")

for completion in llm.generate(["The capital of France is", "Water boils at"], max_tokens=16):
    print(completion.text, completion.finish_reason)

for text in llm.chat([{"role": "user", "content": "What is gravity?"}], stream=True):
    print(text, end="", flush=True)
```

`generate` runs its prompts as one batch. Several Python threads can use one `LLM`, and their requests
then share batches too. Dropping a stream cancels it. A build from source uses no instructions specific
to the machine. For full speed, pass `-C cmake.define.TENSORFORGE_NATIVE=ON` to `pip install`.

## Supported models

SmolLM2-135M-Instruct is the only pretrained checkpoint verified so far. Others should load if they
meet these conditions:

| Part | Requirement |
|---|---|
| Architecture | `model_type: llama` with SiLU, and no attention or MLP biases |
| Attention | Multi-head, grouped-query or multi-query |
| Position encoding | RoPE without scaling |
| Weights | One `model.safetensors` file in F32, F16 or BF16. BF16 matrices stay as they are on the CPU. Everything else is widened to F32 when loaded. INT8 and INT4 are made from any of them while loading |
| Tokenizer | Byte-level BPE with the GPT-2 split pattern, optionally splitting digits |

A config or tokenizer that needs an unimplemented feature is rejected with an error, because ignoring
the feature would produce plausible but wrong text.

## Architecture

```mermaid
flowchart TD
  CLI["tensorforge-generate"] --> GEN["generate(): prefill and decode loop"]
  CLI --> TOK["Tokenizer, StreamDecoder"]
  GEN --> SAM["Sampler"]
  GEN --> MODEL["LlamaModel: order of operations"]
  SRV["tensorforge-serve: HTTP, one thread per connection"] --> ENG["Engine: continuous batching"]
  ENG --> MODEL
  ENG --> PLAN["plan_iteration"]
  ENG --> SAM
  ENG --> PRE["PrefixCache"]
  PRE --> KV
  MODEL --> KV["KvBlockPool, SequenceCache"]
  MODEL --> BE["Backend: shape checks, kernel selection, timing"]
  BE --> CPU["CpuBackend, ThreadPool, CPU kernels"]
  BE -.-> CUDA["CudaBackend, CUDA kernels"]
```

The main design choices are:

- **The device boundary sits at transformer-sized operations.** The model calls operations such as
  `linear` and `attention`, and each backend implements them. A CUDA backend can use a fused, tiled
  attention kernel without changing the model code.
  [ADR 0001](docs/adr/0001-backend-boundary.md) records the alternatives.
- **Prefill, chunked prefill and decoding are one function.** `LlamaModel::forward` takes any number
  of tokens for each sequence in a batch.
- **The cache is paged.** Sequences take fixed-size blocks from one pool, so memory cannot fragment.
  Cache lengths advance only after the last layer, so a failed pass leaves the earlier state intact.
  [ADR 0002](docs/adr/0002-paged-cache-and-admission.md) explains admission, and
  [ADR 0003](docs/adr/0003-prefix-cache.md) how prefixes are shared.
- **Weights are reused while they are in cache.** The linear kernel works on 256 KB tiles of weights
  and handles four weight rows at a time with 16-lane vectors.
- **The engine never waits for a client.** Each connection has its own thread and token queue, and a
  closed connection cancels its request. [ADR 0004](docs/adr/0004-http-server.md) covers the server.
- **Files are untrusted input.** Every safetensors size and offset is checked before use, and user
  text cannot produce chat control tokens.

[ARCHITECTURE.md](ARCHITECTURE.md) covers data layout, ownership, threading and error handling.

### Repository layout

| Path | Contents |
|---|---|
| `include/tensorforge/` | Public headers |
| `src/` | Model, generation, tokenizer and file readers |
| `src/cpu/` | CPU backend and kernels |
| `src/cuda/` | CUDA backend and kernels |
| `src/sched/` | Latency models, kernel profiler, iteration planner and simulator |
| `src/server/` | HTTP parsing, the OpenAI-compatible API and the server |
| `apps/` | `tensorforge-generate`, `-serve`, `-load`, `-bench`, `-perplexity`, `-profile` and `-simulate` |
| `python/` | Python package |
| `tests/` | GoogleTest suite and committed reference data |
| `triton_kernels/` | Triton versions of the main GPU kernels, their tests and benchmark |
| `tools/` | Model download and reference data generators |
| `docs/adr/` | Architecture decision records |

## Correctness

Expected values come from PyTorch and Transformers, not from TensorForge's own output.

| Level | Check |
|---|---|
| Kernel | RMSNorm, RoPE, attention, gated SiLU and softmax against PyTorch or Transformers. The tiled linear kernel against a double-precision loop. |
| CUDA kernel source | Executed on the CPU, each against its CPU counterpart, and as a whole model against Transformers. Also under the thread sanitizer. |
| Model | Logits and greedy tokens of a tiny random Llama model against Transformers, including cached prefill in several chunk sizes |
| Tokenizer | Token ids against Hugging Face tokenizers, and round trips of arbitrary bytes |
| Robustness | Corrupt files, bad shapes, a failed forward pass and concurrent callers |
| Server | Over real sockets: concurrent streams against single generations, disconnects, overload, slow and malformed input, engine failure, shutdown |
| Pretrained model | SmolLM2-135M-Instruct against Transformers, run on request |

For the pretrained model, token ids and 32 greedy tokens matched for all five prompts, the longest
being several hundred tokens. The largest logit difference was 6.4e-5. Twenty more prompts matched for
up to 256 greedy tokens each (x86-64 Linux, 2026-12-21).

All reference data except the pretrained model's is committed, so the default suite needs neither
Python nor a model download. To run the pretrained comparison:

```bash
python3 -m venv .venv && .venv/bin/pip install -r tools/requirements.txt
.venv/bin/python tools/make_model_reference.py models/SmolLM2-135M-Instruct
TENSORFORGE_MODEL_DIR=models/SmolLM2-135M-Instruct ctest --preset release -R ModelReference
```

Pass `--extended` to `make_model_reference.py` to include the twenty longer generations. The test
then takes a few minutes.

## Performance

These are CPU figures for the reference path. They are not a comparison with other engines, and no
GPU results exist yet.

| Threads | Time to first token | Prefill | Decode |
|---:|---:|---:|---:|
| 1 | 3,123 ms | 160 tokens/s | 21.4 tokens/s |
| 2 | 1,764 ms | 284 tokens/s | 34.6 tokens/s |
| 4 | 1,078 ms | 465 tokens/s | 41.9 tokens/s |

SmolLM2-135M-Instruct in F32, one sequence, 501 prompt tokens and 65 generated tokens. Each value is
the median of three runs on 2026-12-21, on a shared 4-thread cloud VM (Intel Xeon at 2.10 GHz with
AVX-512, GCC 13.3, `release` preset). Prefill is prompt tokens divided by time to first token. Expect
variation between runs on shared hardware.

To reproduce, change `--threads`:

```bash
prompt=$(python3 -c 'print("The history of computing is a history of memory. " * 50)')
build/release/tensorforge-generate --model models/SmolLM2-135M-Instruct --prompt "$prompt" \
  --max-new-tokens 65 --ignore-eos --threads 4 > /dev/null
```

With several requests at once, each weight read from memory serves all of them:

| Concurrent requests | Output tokens/s, prefill included | Mean time between tokens |
|---:|---:|---:|
| 1 | 30 | 29 ms |
| 2 | 46 | 34 ms |
| 4 | 67 | 46 ms |
| 8 | 84 | 69 ms |
| 16 | 99 | 113 ms |

Same machine and model, median of three runs on 2026-12-22 with 128 random prompt tokens and 64
generated tokens per request, all arriving together. Reproduce with
`build/release/tensorforge-bench --model models/SmolLM2-135M-Instruct`.

When requests share the start of their prompt, the prefix cache skips that part:

| Concurrent requests | Mean time to first token, nothing shared | 480 of 512 prompt tokens shared |
|---:|---:|---:|
| 1 | 1,439 ms | 153 ms |
| 2 | 2,250 ms | 265 ms |
| 4 | 4,142 ms | 490 ms |

Same machine and method, 16 generated tokens per request, prefix already cached. This is close to the
best case. Prompts with little in common gain nothing. Reproduce with `--prompt-tokens 512
--new-tokens 16 --max-concurrency 4`, with and without `--shared-tokens 480`.

Through the HTTP server, with requests arriving at random times:

| Arrivals per second | Goodput | Output tokens/s | Time to first token, p50 / p95 | Time per token, p50 |
|---:|---:|---:|---:|---:|
| 0.5 | 0.40 | 14 | 0.30 / 0.73 s | 32 ms |
| 1 | 0.68 | 27 | 0.35 / 0.94 s | 44 ms |
| 2 | 0.65 | 49 | 0.52 / 1.77 s | 78 ms |
| 4 | 0.00 | 68 | 1.83 / 3.80 s | 264 ms |

Goodput counts the requests per second that got their first token within 1 s and later tokens within
100 ms on average. At 4 arrivals per second the server produces the most tokens and almost no request
meets its targets, which is the problem that latency-aware scheduling addresses. Median of three seeds
with 40 requests each, on the same machine as above, on 2026-12-22. The load generator shared the
machine with the server. Prompts have a median of 128 random tokens and answers of 32. So few requests
give a coarse picture: at 2 arrivals per second, goodput ranged from 0.28 to 0.94 between seeds. To
reproduce, start `tensorforge-serve` with its defaults and run this with `--seed` 0, 1 and 2:

```bash
build/release/tensorforge-load --requests 40 --rates 0.5,1,2,4 --itl-target 0.1 --last-token-id 49151
```

The tables above were measured with weights widened to F32. By default the CPU backend now keeps BF16
matrices as they are and widens them in registers, which needs half the memory and gives bit-identical
results:

| Threads | Decode, F32 weights | Decode, BF16 weights | Time to first token, F32 / BF16 |
|---:|---:|---:|---:|
| 1 | 18.4 tokens/s | 25.9 tokens/s | 4,379 / 4,045 ms |
| 2 | 28.6 tokens/s | 40.7 tokens/s | 2,247 / 2,148 ms |
| 4 | 33.0 tokens/s | 42.9 tokens/s | 1,357 / 1,382 ms |

Same machine, model and prompt as the first table, median of five alternating runs on 2026-12-22. The
shared machine was slower than on the day before, so compare only within this table. To reproduce, add
`--weights f32` or `--weights compact` to the first command.

Quantized weights are smaller still, at the price of accuracy:

| Weights | Memory | Perplexity | Decode, 1 thread | Decode, 4 threads |
|---|---:|---:|---:|---:|
| BF16 | 269 MB | 22.48 | 30.6 tokens/s | 38.3 tokens/s |
| INT8 | 143 MB | 22.54 | 37.2 tokens/s | 40.8 tokens/s |
| INT4 | 90 MB | 28.27 | 40.0 tokens/s | 46.3 tokens/s |

Perplexity measures how well the model predicts a text, and lower is better. INT8 is nearly free. INT4
makes this model clearly worse, and small models are known to suffer more from it than large ones, so
measure before using it. Perplexity is over the first 20,480 tokens of the WikiText-2 test set in
windows of 512. Speed is the median of three runs with the same prompt as above, on 2026-12-22. To
reproduce, get `wiki.test.raw` from
[wikitext-2-raw-v1.zip](https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip):

```bash
build/release/tensorforge-perplexity --model models/SmolLM2-135M-Instruct --file wiki.test.raw \
  --max-tokens 20480
```

Speculative decoding with `--speculate lookup` helps when the answer repeats parts of the prompt, and
costs nothing measurable when it does not:

| Model | Prompt | Decode, off | Decode, lookup |
|---|---|---:|---:|
| SmolLM2-360M | Rename a variable in a function | 25.6 tokens/s | 74.1 tokens/s |
| SmolLM2-360M | Write a short story | 25.5 tokens/s | 25.5 tokens/s |
| SmolLM2-135M | Rename a variable in a function | 46.2 tokens/s | 135.6 tokens/s |
| SmolLM2-135M | Write a short story | 46.0 tokens/s | 48.3 tokens/s |

Median of five runs with 4 threads and BF16 weights on 2026-12-22. The renaming task is close to the
best case, because the answer is almost a copy. The outputs were identical. Letting the 135M model
guess for the 360M model gave no gain: its guesses were right 40 to 100 percent of the time, but it
takes half as long per token as the model it helps.

Decoding reads every weight for every token: 540 MB in F32, 270 MB in BF16. That makes the speed of
memory its main limit. Prefill reuses each weight across the whole prompt, which is why it is faster per
token and gains more from extra threads. [LEARNING_NOTES.md](LEARNING_NOTES.md) works through the arithmetic.

## Research direction

**Question:** does choosing the batch and the kernel variants together, from measured latency,
improve serving goodput over choosing them separately?

The fastest kernel can depend on batch size, sequence length and the mix of prefill and decoding, and
the best batch depends in turn on how fast its kernels run. The planned scheduler will learn a cost
model from kernel timings and search both choices together under latency targets.

**Stopping rule:** an oracle scheduler with perfect cost knowledge must first beat the best baseline
by at least 10 percent in goodput. If it does not, this direction will be dropped.

This is a hypothesis with no hardware results, and the project makes no claim of novelty. In
simulations on invented stepped latency profiles, joint selection beat the best fixed token budget by
2 to 3 percent, and the oracle did no better. Measured GPU latency tables will decide.
[docs/scheduling.md](docs/scheduling.md) has the method, the numbers and their limits. To rerun:

```bash
build/release/tensorforge-simulate --profile stepped
```

## Roadmap

1. **CPU reference path.** Done.
2. **Scheduler and simulator.** Done: policies as pure functions, replayed against synthetic
   workloads.
3. **CUDA backend.** In progress. All operations are written and await their first GPU run. Next
   is tuning against cuBLAS and PyTorch.
4. **Serving.** Done on the CPU: continuous batching, the paged KV cache, the prefix cache and an
   OpenAI-compatible streaming server with a load generator.
5. **Experiment.** Joint batch and kernel selection against static policies, with ablations.
6. **Extensions.** INT8 and INT4 kernels for CUDA, speculative decoding in the server, and
   multi-GPU execution.

Order and scope may change with measurements. Finished work is listed in
[CHANGELOG.md](CHANGELOG.md).

## Development

| Preset | Purpose |
|---|---|
| `release` | Optimized for the build machine's CPU. Use it for measurements. |
| `portable` | Optimized without machine-specific instructions |
| `debug` | No optimization, for debugging |
| `asan` | Address and undefined-behavior sanitizers |
| `tsan` | Thread sanitizer |
| `cuda` | Adds the CUDA backend. Needs the CUDA toolkit, see [docs/gpu.md](docs/gpu.md) |

Each preset configures, builds and tests the same way as in [Build and test](#build-and-test), into
`build/<preset>`. All presets treat compiler warnings as errors.

CI runs on every pull request: GCC and Clang on Linux, Apple Clang on Apple silicon, both sanitizer
presets, a CUDA build without a GPU, the Python package, and a formatting check.

### Contributing

Bug reports and focused pull requests are welcome. For larger changes, open an issue first.

- Add tests with the code. New kernels need a comparison with an independent reference.
- Format with clang-format 18: `git ls-files '*.h' '*.cpp' '*.cu' | xargs clang-format-18 -i`
- Use [Conventional Commits](https://www.conventionalcommits.org/) for commit messages.
- Report the hardware, compiler and command with any performance figure.
- Record decisions with lasting consequences in `docs/adr`.

### Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): layers, data layout, ownership and current limits
- [LEARNING_NOTES.md](LEARNING_NOTES.md): the concepts behind each component, with exercises
- [docs/scheduling.md](docs/scheduling.md): the planner, the simulator and first findings
- [docs/gpu.md](docs/gpu.md): the CUDA kernels, how they are tested, and the plan for the first GPU run
- [docs/adr](docs/adr): architecture decision records
- [CHANGELOG.md](CHANGELOG.md): notable changes

## License

TensorForge is licensed under [Apache-2.0](LICENSE). Model weights are downloaded separately under
their own license.
