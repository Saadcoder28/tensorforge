# ADR 0003: Prefix cache as a tree of full blocks

Status: accepted, 2026-12-22

## Context

Many requests start with the same tokens: a system prompt, few-shot examples, or the earlier turns of a
conversation. Their keys and values are identical, because each position depends only on the tokens up
to it. Recomputing them dominates the time to first token.

## Decision

- **Share whole blocks, by reference count.** A full block is never written again, so sharing needs no
  copies. At most `block_tokens - 1` known tokens are recomputed per request.
- **Find prefixes in a tree keyed by tokens.** Each node holds one block and its tokens. Hash tables of
  chained block hashes are a common alternative. They are flatter, but a collision would silently serve
  another prompt's state. Comparing tokens rules that out.
- **Remember a prompt when its prefill ends, and the answer when the request finishes.** Requests that
  arrive together therefore do not share with each other until the first has finished its prompt.
- **Evict on demand, least recently used leaf first.** Cached prefixes use only memory that is free
  anyway. If evicting everything unused would still not admit the next request, nothing is evicted.
- **Always run the last prompt token**, because its logits are needed.

## Consequences

- Outputs do not change. The tests compare every request with running it alone, while prefixes are shared
  and evicted.
- A backend whose results depend on batch shape, as GPU kernels may, can give slightly different values
  for a cached prefix than for a recomputed one.
- Response time reveals whether a prefix was used recently. `EngineOptions::prefix_cache` turns the
  cache off where users must not learn that about each other.
- The planner needs no change. A cached prefix is a shorter prefill with a longer context.
- The pending prefill of requests with a common prefix could be merged, and admission could prefer
  requests whose prefix is cached. Neither is done.
