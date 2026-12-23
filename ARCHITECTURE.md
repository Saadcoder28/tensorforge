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
contains no tensors, so a CUDA backend replaces the bottom row and nothing else. `CudaBackend`
does that. It has never run on a GPU, so its execution and correctness there are
unverified. See [docs/gpu.md](docs/gpu.md).

The scheduler in `sched/` does not depend on this stack. `plan_iteration` maps queue state and a
latency model to the next batch and kernel. The simulator and `Engine` both call it. See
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

## Continuous batching

`Engine` serves many requests at once. Each `step()`:

1. Finishes cancelled requests and returns their cache blocks.
2. Admits queued requests in arrival order while blocks and batch slots last.
3. Asks the planner for the next prefill chunks and kernel.
4. Runs one batched forward pass, then samples a token for each request that is due one.
5. Streams the tokens and releases finished requests.

`submit` and `cancel` may be called from any thread and only touch a locked queue. Everything else
belongs to the thread that calls `step`. A full queue makes `submit` return nothing, which is how the
engine pushes back on callers. Each request has its own sampler, so its output does not depend on
what it shares a batch with. The tests check that against running every request alone.

## HTTP server

`Server` puts `Engine` behind OpenAI's completion endpoints. One thread accepts connections, one runs the
engine, and each connection has its own.

1. `HttpRequestParser` turns bytes into a request, and `parse_completion_request` turns its JSON into
   tokens and options. Both are pure and refuse what they do not implement.
2. The connection's thread submits the request and wakes the engine thread, which sleeps when idle.
3. The engine's callbacks append tokens to an `Exchange` that belongs to the request. They never touch a
   socket.
4. The connection's thread takes the tokens, decodes them to text and sends it. If the client has gone, it
   cancels the request.

See [ADR 0004](docs/adr/0004-http-server.md).

## Python module

`python/bindings.cpp` puts one `Engine` behind a mutex. A Python thread that waits for its request runs
iterations itself, and each iteration advances the requests of all threads. Python's global lock is
released while an iteration runs, and never waited for while the mutex is held, so the two cannot
deadlock. Signals are checked between iterations.

## KV cache memory

`KvBlockPool` allocates all cache memory once and cuts it into blocks of a fixed number of positions,
each covering every layer. `SequenceCache` holds the blocks of one sequence and returns them when it
is truncated or destroyed. Fixed-size blocks cannot fragment the pool, and a sequence wastes less
than one block.

`PrefixCache` lets sequences share blocks. It keeps the full blocks of finished prompts and answers in a
tree keyed by their tokens, and blocks are reference counted. On admission a request adopts the blocks
of its longest known prefix and starts prefilling after them. Only full blocks are shared and those are
never written again. When memory runs short, prefixes that no request uses are evicted, least recently
used first. See [ADR 0003](docs/adr/0003-prefix-cache.md).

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

- No preemption: admission reserves cache for the longest possible output.
- The server has no TLS and no authentication, and one connection per request.
- Llama-architecture checkpoints in a single safetensors file. No RoPE scaling, no biases.
- F32 arithmetic only. The CUDA backend is untested on hardware. BF16 matrices stay BF16 in memory on
  the CPU and are widened as they are read. INT8 and INT4 weights exist on the CPU only. The CUDA backend and F16 checkpoints widen when loading.
- Little-endian machines with POSIX memory mapping: Linux and macOS.

Decisions with lasting consequences are recorded in [docs/adr](docs/adr).
