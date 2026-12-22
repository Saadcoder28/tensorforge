# Benchmarks

All results here are from the CPU. **No GPU result exists yet**, and nothing here compares TensorForge with
other engines. Every table names its command, machine and date.

## Rules

- A number is published only with the command that reproduces it.
- Timings are medians of repeated runs. Where the text says alternating, the compared variants took turns,
  so that a slow phase of the machine hits all of them.
- A table is compared only within itself. The shared machine varied by 10 to 25 percent between runs and
  more between days.
- Results that go against the project are kept, such as the draft model that gave no gain.

The machine is a shared 4-thread cloud VM with an Intel Xeon at 2.10 GHz and AVX-512, GCC 13.3 and the
`release` preset.

## One request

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

## Several requests at once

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

## Prefix cache

When requests share the start of their prompt, the prefix cache skips that part:

| Concurrent requests | Mean time to first token, nothing shared | 480 of 512 prompt tokens shared |
|---:|---:|---:|
| 1 | 1,439 ms | 153 ms |
| 2 | 2,250 ms | 265 ms |
| 4 | 4,142 ms | 490 ms |

Same machine and method, 16 generated tokens per request, prefix already cached. This is close to the
best case. Prompts with little in common gain nothing. Reproduce with `--prompt-tokens 512
--new-tokens 16 --max-concurrency 4`, with and without `--shared-tokens 480`.

## Through the server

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

## Weight formats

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

## Speculative decoding

Speculative decoding with `--speculate lookup` helps when the answer repeats parts of the prompt, and
costs nothing measurable when it does not:

| Model | Prompt | Decode, off | Decode, lookup |
|---|---|---:|---:|
| SmolLM2-360M | Rename a variable in a function | 26.1 tokens/s | 55.2 tokens/s |
| SmolLM2-360M | Write a short story | 25.5 tokens/s | 26.5 tokens/s |
| SmolLM2-135M | Rename a variable in a function | 48.0 tokens/s | 87.0 tokens/s |
| SmolLM2-135M | Write a short story | 50.3 tokens/s | 49.0 tokens/s |

Median of five alternating runs with 4 threads and BF16 weights on 2026-12-22. The outputs were
identical with and without guessing. The differences for the story are within the spread of the runs. How
much renaming gains depends on the prompt: an earlier one, whose text was not kept, gained almost three
times. To reproduce, with `--speculate off` and `lookup`:

```bash
prompt='Rename the variable `total` to `amount` in this function and print the whole function:

def summarize(orders):
    total = 0
    for order in orders:
        if order.paid:
            total += order.price * order.count
        else:
            total += order.deposit
    print("total:", total)
    return total
'
build/release/tensorforge-generate --model models/SmolLM2-360M-Instruct --chat --prompt "$prompt" \
  --max-new-tokens 128 --threads 4 --speculate lookup
```

The prompt of the story is `Write a short story about a lighthouse keeper.`

Letting the 135M model guess for the 360M model gave no gain in earlier runs: its guesses were right 40 to
100 percent of the time, but it takes half as long per token as the model it helps. Those prompts were not
kept either.

## Reading these numbers

Decoding reads every weight for every token: 540 MB in F32, 270 MB in BF16. That makes the speed of
memory its main limit. Prefill reuses each weight across the whole prompt, which is why it is faster per
token and gains more from extra threads. [LEARNING_NOTES.md](LEARNING_NOTES.md) works through the arithmetic.

## GPU results

Empty until measured. [docs/gpu.md](docs/gpu.md#first-session-on-a-gpu) describes the session that fills
these tables, and the files it writes.

| Correctness | Result |
|---|---|
| Kernels against the CPU backend | Not run |
| SmolLM2-135M with all pairs of kernels against the CPU backend | Not run |

| Matrix product, 576 x 1536 | 1 row | 64 rows | 65 rows | 512 rows | 2048 rows |
|---|---:|---:|---:|---:|---:|
| Fastest custom kernel | | | | | |
| Share of cuBLAS speed | | | | | |
| Triton, F32 | | | | | |
| Triton, BF16 | | | | | |

| Attention, 2048 cached tokens | 1 row | 32 rows | 512 rows |
|---|---:|---:|---:|
| `online` | | | |
| `tiled` | | | |
| Triton | | | |

| SmolLM2-135M, concurrent requests | 1 | 4 | 16 |
|---|---:|---:|---:|
| Output tokens/s | | | |

| Headroom of the scheduler, on measured timings | Goodput |
|---|---:|
| Best simple policy | |
| Oracle | |
