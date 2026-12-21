# Architecture

```
apps/generate.cpp        command line, ChatML prompt
      │
Tokenizer ── generate() ── Sampler          text ⇄ tokens, the decode loop, token choice
                 │
             LlamaModel ── KvCache          order of operations, cached keys and values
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
| Cached key, value | `[position, kv_heads, head_dim]` | New positions append in place. A page is one contiguous block. |

## One forward pass

`LlamaModel::forward` takes any number of tokens and a cache that knows how many positions came
before. Prefill passes the prompt, chunked prefill passes slices of it, and decoding passes one
token. For each layer:

1. Normalize the hidden states and project them to query, key and value. Key and value are written
   directly into the cache.
2. Rotate query and key by their absolute positions.
3. Attend from the new rows to every cached row at or before each one.
4. Project back and add to the hidden states.
5. Normalize again, apply the gated MLP and add.

The cache length advances only after the last layer. If a pass throws, the cache still describes the
state before it.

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
