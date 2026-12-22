# ADR 0002: Paged KV cache with reservation at admission

Status: accepted, 2026-12-22

## Context

Sequences in a batch have different and growing lengths. Giving each one contiguous memory for its
longest possible length either wastes memory or needs copying, and freed regions of different sizes
fragment. The engine must also decide what happens when cache memory runs out.

## Decision

- Allocate all cache memory once and cut it into equal blocks. A block covers a fixed number of
  positions in every layer. Attention receives a block list per sequence.
- Reserve the longest possible output when a request is admitted. A running request can then never
  run out of cache, so the engine needs no preemption yet.
- Give each block exactly one owner. Prefix sharing will need reference counts.
  ([ADR 0003](0003-prefix-cache.md)
  added them.)

## Consequences

- Writing keys and values needs a scatter step, where the earlier contiguous cache was written in
  place. Decoding speed on the CPU showed no loss beyond run-to-run variation.
- Requests that stop early leave reserved memory idle while they run. Preemption or optimistic
  admission would use it, at the cost of recomputing or copying evicted sequences.
- Every backend must implement attention over blocks, including the CUDA kernel.
