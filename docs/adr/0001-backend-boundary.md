# ADR 0001: Where the device boundary sits

Status: accepted, 2026-12-21

## Context

The CPU code is the reference for the CUDA kernels that come next. The boundary between model code
and device code decides how much of the model is written once, and whether the planned research on
choosing batch size and kernels together can see and control what it needs.

## Decision

`Backend` exposes transformer-sized operations: `linear`, `rms_norm`, `apply_rope`, `attention`,
`gated_silu`, `add` and `embed`. Public methods validate shapes, time the call and then dispatch to
one `run_*` hook per operation.

- **Not scalar or elementwise operations.** Attention built from matmul, softmax and matmul would
  force a GPU to write the full score matrix to memory, which FlashAttention exists to avoid.
- **Not whole layers.** Each backend would then repeat the model's structure, and a kernel could not
  be compared with its CPU counterpart in isolation.
- **Named variants per operation.** `select_variant` switches kernels at run time, and an observer
  receives the variant, sizes and duration of each call. These are the inputs of the planned cost
  model.

## Consequences

- One virtual call per operation, which is negligible next to the work an operation does.
- Fusing across operations, such as RMSNorm with the projection after it, needs a new operation.
- Timing calls `synchronize()` around each operation, so an observed GPU run loses the overlap
  between kernels. The CUDA backend should add event-based timing for production use.
- The interface handles one sequence per call. Batching several sequences will extend `attention`
  and the cache arguments, and that change is expected.
