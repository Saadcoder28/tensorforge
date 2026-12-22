# Technical report (outline)

**Status: outline.** Passages in *italics* say what belongs there. Nothing is filled in until it has been
measured, and the abstract is written last.

Working title: *Does choosing batches and kernels together help LLM serving on one GPU?*

## Abstract

*Question, method, main result with its interval, and the main limitation. Four sentences.*

## 1. Introduction

*Prefill is limited by arithmetic and decoding by memory. Mixing them shares the GPU, and the size of the
mix is usually a hand-tuned constant. State the hypothesis from [RESEARCH.md](../RESEARCH.md) and
whether it held.*

## 2. Background and related work

*Chunked prefill, kernel choice by batch size, deadline-based chunks. Read every cited paper in full first,
and check each number against its PDF.*

## 3. System

*One page, from [ARCHITECTURE.md](../ARCHITECTURE.md): engine, paged cache, planner as a pure function.
Say what is not implemented.*

## 4. Kernels

*Design of the matrix and attention kernels. Then the evidence:*

| Figure or table | Source | State |
|---|---|---|
| Error of each kernel against the CPU backend | `kernels.xml`, `model.xml` | Not measured |
| Time against rows, for each matrix kernel and cuBLAS | `linear.csv`, `linear-large.csv` | Not measured |
| Attention, `online` against `tiled` | `attention.csv` | Not measured |
| CUDA against Triton, at equal precision | `triton-linear.csv`, `triton-attention.csv` | Not measured |
| Counters that explain the differences | `counters-*.csv` | Not measured |

*Answer here: do the steps exist, where are they, and does time ever fall as rows grow?*

## 5. Headroom

*Simulated goodput of each policy on the measured table, with the 10 percent gate drawn in. If the gate
fails, sections 6 and 7 are replaced by an analysis of why.*

## 6. Joint selection on the GPU

| Figure or table | State |
|---|---|
| Goodput against arrival rate, all policies, with intervals | Not measured |
| Ablations at the rate where the difference is largest | Not measured |
| Predicted against actual iteration time | Not measured |
| Workload whose load alternates | Not implemented |

## 7. Discussion

*Where the gap between policy and oracle goes. When a fixed, aligned budget is enough. What would change
on another GPU or with a larger model.*

## 8. Limitations

*One GPU, one model family, F32 kernels, no preemption, synthetic workloads, and the others listed in
RESEARCH.md.*

## 9. Conclusion

*Confirmed or rejected, and by how much.*

## Reproducing

*Commit, driver, toolkit, GPU, and one command per figure. The raw files of the session are published
unchanged.*
