# Architecture

```
apps/generate.cpp        command line, ChatML prompt
      │
Tokenizer ── generate() ── Sampler          text ⇄ tokens, the decode loop, token choice
                 │
             LlamaModel ── KvBlockPool      order of operations, cached keys and values
                 │
              Backend                       shape checks, kernel choice, timing
                 │
             CpuBackend ── cpu/kernels      arithmetic on raw arrays, ThreadPool
```

Each layer uses only the ones below it. `LlamaModel` contains no arithmetic and `cpu/kernels`
contains no tensors, so a CUDA backend replaces the bottom row and nothing else.

The scheduler in `sched/` stands beside this stack and does not depend on it. `plan_iteration` maps
queue state and a latency model to the next batch and kernel. Today only the simulator calls it. See
[docs/scheduling.md](docs/scheduling.md).

## Data layout

Everything is dense and row-major.

| Data | Shape | Reason |
|---|---|---|
| Linear weight | `[out, in]` | Checkpoint order. Each output is a dot product of contiguous rows. |
| Hidden states | `[position, hidden]` | One token's features are contiguous. |
| Query | `[position, heads, head_dim]` | Same memory as the flat projection output, so no transpose. |
| Cached key, value | `[block · block_tokens + offset, kv_heads, head_dim]` | A block is contiguous, and any free block fits any sequence. |

## One forward pass

`LlamaModel::forward` takes a batch of sequences, each with any number of new tokens and its own
cache. Prefill passes a prompt, chunked prefill passes slices of it, and decoding passes one token.
One batch can mix them. All new tokens become rows of the same matrices, so the linear layers do not
know that sequences exist. Only three things are per sequence: positions, cache rows and what
attention may see. For each layer:

1. Normalize the hidden states and project them to query, key and value.
2. Rotate query and key by their absolute positions.
3. Store the new keys and values in the cache blocks of their sequence.
4. Attend from each new row to the cached rows of its own sequence at or before it.
5. Project back and add to the hidden states.
6. Normalize again, apply the gated MLP and add.

The blocks are reserved before any work starts, and the cache lengths advance only after the last
layer. If a pass throws, every cache still describes the state before it.

## KV cache memory

`KvBlockPool` allocates all cache memory once and cuts it into blocks of a fixed number of positions,
each covering every layer. `SequenceCache` holds the blocks of one sequence and returns them when it
is truncated or destroyed. Fixed-size blocks cannot fragment the pool, and a sequence wastes less
than one block. Blocks are not shared between sequences yet.

## Ownership and threads

- A `Tensor` is a handle: a shared `Buffer`, an offset, a type and a shape. Slices and reshapes share
  the buffer. The buffer's deleter belongs to the backend, so a GPU memory pool can reclaim blocks.
- Checkpoint files are memory-mapped and converted to F32 one tensor at a time.
- A loaded model is immutable. A backend serves one thread at a time. `ThreadPool` parallelizes
  inside single operations.

## Errors

Bad input, malformed files and unsupported model features throw `tensorforge::Error`. File readers
check every size and offset before use. Config and tokenizer readers refuse features that are not
implemented, because ignoring one would produce plausible but wrong text.

## Limits today

- One sequence at a time. The planner exists, but no batched execution or server uses it yet.
- Llama-architecture checkpoints in a single safetensors file. No RoPE scaling, no biases.
- F32 arithmetic on the CPU only. BF16 and F16 weights are widened when loaded.
- Little-endian machines with POSIX memory mapping: Linux and macOS.

Decisions with lasting consequences are recorded in [docs/adr](docs/adr).
