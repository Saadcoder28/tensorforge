# Scheduling: planner, simulator and first findings

## The question

Each engine iteration processes one token for every decoding request, plus a chunk of prompt tokens.
A larger chunk serves new requests sooner and delays every decoding request. Kernel run time is not
smooth in the batch size, and different kernels are fastest at different sizes. The research
hypothesis is that choosing the chunk and the kernel together, from measured latencies, raises
goodput by at least 10 percent over the best simpler policy.

Goodput is the number of requests per second that meet both latency targets: time to first token, and
mean time per token after it.

## The planner

`plan_iteration(state, policy, chunk_model, kernel_model)` is a pure function. It reads no clock and
no device, so every decision can be replayed in a test.

The deadline policies find the tightest slack among decoding requests, then take the largest batch
predicted to finish within it. The search is a linear scan from the largest measured size down. Binary
search would be wrong, because with a stepped profile a larger batch can be faster than a smaller one.

| Policy | Chunk | Kernel |
|---|---|---|
| `fixed-N`, `fixed64-N` | Budget of N rows, optionally rounded down to a multiple of 64 | Fastest for that chunk |
| `linear`, `linear64` | Deadline, from a least-squares line | Fastest for that chunk |
| `monotone-table` | Deadline, from a table forced to never fall | Fastest for that chunk |
| `one-kernel` | Deadline | Always the first |
| `joint-no-padding` | Deadline, searched over all kernels | From the same search |
| `joint` | As above, and may pad to a larger measured shape | From the same search |
| `oracle` | As `joint`, with exact latencies and noise known in advance | From the same search |

The oracle knows latencies perfectly but still decides one iteration at a time. It is a strong
reference, not a proven upper bound.

## The simulator

Requests arrive as a Poisson process that does not slow down when the engine does. Lengths are
log-normal. Admission is first come, first served and reserves cache for the whole prompt and output.
Every policy sees the same requests and the same noise.

## First findings, on invented latency profiles

**These numbers are not measurements of any hardware.** The profiles in `apps/simulate.cpp` are made
up. They answer a narrower question: what would the hardware have to look like for the idea to pay?

Best goodput over eight arrival rates, in requests per second, 600 requests and 5 workloads per point:

| Profile | Best fixed budget | Best linear | `monotone-table` | `joint` | `oracle` |
|---|---|---|---|---|---|
| `smooth`: no steps | 5.40 | 5.58 | 5.55 | 5.55 | 5.60 |
| `stepped`: three tile sizes | 6.56 | 5.91 | 6.69 | 6.69 | 6.72 |
| `dips`: stepped, and slower off the 64-row grid | 6.48 | 5.66 | 5.38 | 6.69 | 6.67 |

- **The headroom is small here.** Joint selection beats the best fixed budget by about 2 to 3 percent
  on the two stepped profiles. That is far below the 10 percent target, and the oracle does no better.
- **A well-tuned, aligned fixed budget is a strong baseline.** It was picked with hindsight out of 14
  settings. A budget of 800 instead of 300 loses 6 to 9 percent on the stepped profiles, so not
  needing to tune is a real benefit even where peak goodput barely moves.
- **Joint selection separates from the monotone table only if latency actually falls somewhere as
  batches grow.** That happens in `dips`, where it gains 24 percent over that baseline. Without such
  dips the two make the same choices.
- **The control behaves.** With no steps, the policies that search the table are within 1 percent of
  the oracle and of each other.

## Known gap in the latency model

`Load` describes an iteration by its rows and total cached tokens. Attention work actually grows with
query rows times context for each sequence, so a prefill chunk against a long context is
underestimated. The engine reports predicted and actual time for each iteration, which will show how
much this matters once real tables exist.

## What this means for the GPU work

1. Measure latency tables first, before building the full server. `tensorforge-profile` does this, and
   [gpu.md](gpu.md) describes the run. Two features decide the outcome:
   whether run time ever falls as rows grow, and how much of a whole iteration the steps make up.
2. Rerun this comparison with the measured tables. If the oracle still gains under 10 percent, stop
   and switch to the fallback, as the study planned.
3. The workload here is steady. A mix that shifts over time would hurt a fixed budget more. That case
   has not been simulated, and it should be specified before looking at results.

Reproduce with `build/release/tensorforge-simulate --profile stepped` (also `dips` and `smooth`). Each
takes about a minute.
