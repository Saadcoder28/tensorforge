# Research plan

**Status: a hypothesis with no hardware results.** This page fixes the question, the baselines and the
stopping rules before any GPU timing exists, so that they cannot be adjusted to the outcome.

## Question

Each engine iteration computes one token for every decoding request plus a chunk of prompt tokens. The
scheduler chooses the chunk, and the engine chooses the kernels. Usually these are separate decisions.

**Hypothesis:** on one GPU with a mix of prefill and decoding, choosing both together from measured
latencies raises goodput by at least 10 percent over the best simpler policy, at equal latency targets.

Goodput counts requests per second that meet both targets: time to first token, and mean time per token
after it.

**Why it could work.** Kernels work on tiles, so run time rises in steps, and the steps of different
kernels fall in different places. A larger batch may then take no longer than a smaller one.

**Why it could fail.** Decoding is limited by memory bandwidth, which no kernel choice changes. Rounding
every chunk to a multiple of 64 may already capture most of the gain.

## Related work

| Work | What it does | What is different here |
|---|---|---|
| [Sarathi-Serve](https://www.usenix.org/system/files/osdi24-agrawal.pdf) | Splits prompts into chunks under a fixed token budget | The budget follows from measured latencies |
| [FlashDecoding++](https://proceedings.mlsys.org/paper_files/paper/2024/file/5321b1dabcd2be188d796c21b733e8c7-Paper-Conference.pdf) | Chooses a matrix kernel by batch size, from profiles | The batch is also chosen to suit the kernels |
| [SLOWEAVE](https://arxiv.org/html/2609.07883) | Takes the largest chunk that meets the tightest deadline, from a profiled table that is forced to rise | Kernels are part of the search, and the table may fall |
| [SlidingServe](https://arxiv.org/html/2606.05933v1) | Plans budgets ahead with a linear latency model | The model represents steps |
| [RAD and SLAI](https://arxiv.org/pdf/2508.01002) | Aligns batches to matrix tiles with a modelled staircase | Steps are measured, over several kernels |

**No claim of novelty is made.** The search was done on 2026-12-21, and the papers were read as extracted
summaries, not in full. Before any publication, repeat the search, read these papers completely and
read [AgentCompile](https://arxiv.org/html/2606.07665) and [PAT](https://arxiv.org/html/2511.22333v3),
which were found but not opened.

## Gate 1: are the kernels good enough?

The best tiled kernel must reach 60 percent of cuBLAS on large batches. With weak kernels, choosing between
them would look more valuable than it is. cuBLAS is also one of the variants that every policy may
choose.

## Gate 2: is there anything to gain?

Replay the policies in the simulator with the measured table. The `oracle` knows every latency in advance.

- **Continue** if its best goodput is at least 10 percent above that of the best of `fixed-N`,
  `fixed64-N`, `linear` and `linear64`.
- **Stop** otherwise, and publish the table and the negative result.

The simulated table covers matrix products only, and everything left out takes the same time under every
policy. This test therefore flatters the hypothesis: failing it is strong evidence, passing it is only permission to
go on. It says nothing about the choice between attention kernels or about a load that changes.

On invented latency profiles, joint selection gained 2 to 3 percent over the best fixed budget and the
oracle no more. [docs/scheduling.md](docs/scheduling.md) has the numbers and their limits. That is a
warning, not a result, because the profiles describe no real device.

## Experiment

Only if both gates pass.

| | |
|---|---|
| Hardware | One RTX 6000 Ada, then a second architecture to see whether the steps move |
| Workload | Poisson arrivals, log-normal lengths, at least 600 requests per run. A second one alternates between half and one and a half times the mean rate, because a fixed budget cannot adapt to that |
| Load | Rates from well below to beyond the capacity of the device |
| Repetitions | At least five seeds per point. All policies see the same requests |
| Reported | Goodput with 95 percent bootstrap intervals over the paired differences, and p50, p95 and p99 of both latencies |
| Also reported | Error of the predicted iteration times, and time spent planning |

The alternating workload is not implemented yet.

**Ablations.** Each removes one part of the joint policy, and all of them exist in the planner:

| Policy | Leaves out |
|---|---|
| `one-kernel` | Choice of kernel |
| `fixed-N`, `fixed64-N` | Choice of chunk |
| `monotone-table` | Joint search, and tables that fall |
| `joint-no-padding` | Padding to a larger, faster shape |
| `linear`, `linear64` | The measured table |

`monotone-table` is the policy closest to published work. If `joint` beats the fixed budgets but not this
one, the gain belongs to the table and not to the joint choice, and the report has to say so.

## Threats to validity

- **Tuned baselines.** The best fixed budget is picked with hindsight, which favours the baseline. An
  untuned one would favour the hypothesis. Both are reported.
- **Attention cost.** The latency model counts rows and cached tokens, but attention grows with rows times
  context. The error of the predictions will show how much this matters.
- **Small models** make the fixed cost of each kernel start look large. The 1B shapes are timed as well.
- **Throttling and other tenants** shift timings. Clocks, power and temperature are recorded every second.
