# Learning notes

How each part works, why it is built this way, and what to be able to explain without the code open.
Measurements are from one 4-thread cloud VM (Intel Xeon with AVX-512, GCC 13, `release` preset, shared
hardware) on 2026-12-21. Treat them as rough: repeated runs varied by 10 to 25 percent.

## 1. What a decoder does

A language model maps a token sequence to one score per vocabulary entry, the logits for the next
token. Generation runs it, picks a token, appends it and repeats (`src/generator.cpp`).

SmolLM2-135M has 30 layers, a hidden size of 576 and 49,152 tokens. Each layer updates a running
vector per position, the residual stream, twice (`LlamaModel::forward` in `src/llama.cpp`):

```
hidden += W_o · attention(q, k, v)          with q, k, v projected from norm(hidden)
hidden += W_down · (silu(W_gate · x) * W_up · x)   with x = norm(hidden)
```

Attention moves information between positions. The MLP works on each position alone.

## 2. Matrix multiply, and why the first version was slow

Nearly all the time goes to `out = x · Wᵀ`. Checkpoints store `W` as `[out, in]`, so each output is
the dot product of two contiguous rows (`src/cpu/linear.cpp`). Three ideas make it fast:

- **SIMD lanes.** Floating-point addition is not associative, so a compiler may not split
  `sum += x[i] * w[i]` into parallel lanes unless told that reordering is fine. `-ffast-math` says
  so globally but also lets it assume infinities never happen, which breaks masking. We keep 16
  explicit partial sums instead.
- **Unrolling by four rows.** Each loaded piece of `x` is used by four weight rows, and several
  independent multiply-adds are in flight at once, which hides their latency.
- **Tiling.** With many input rows, a 256 KB block of weights is reused by every row before moving
  on, so it is read from memory once and from cache afterwards.

The first version kept the partial sums in plain arrays. It passed every test and ran at 3 GFLOP/s on
one thread. The profile put 96 percent of the time in `linear`. Switching to compiler vector types, which stay in
registers, gave 25 GFLOP/s with the same arithmetic. The likely cause is that GCC wrote the arrays
back to memory on every step; confirming that in the assembly is a good exercise.

**The GPU version:** tiles become shared memory, lanes become warps and Tensor Cores, and the same
question decides performance: how often is each weight reused per load?

## 3. Prefill is limited by arithmetic, decoding by memory

Arithmetic intensity is operations per byte moved. One token uses each 4-byte weight for one multiply
and one add, so 0.5 FLOP per byte. With `n` tokens at once it is up to `n / 2`.

- **Decoding:** each token reads about 135M weights × 4 bytes = 540 MB. At the measured 35 tokens per
  second that is about 19 GB/s of weights. More threads helped little: 17, 27 and 32 tokens per second
  with 1, 2 and 4 threads.
- **Prefill:** 501 tokens took about 1.3 s, or 390 tokens per second, over ten times the
  decoding rate on the same hardware.

This is the central fact of inference serving. Batching several sequences reuses each weight and
raises intensity, quantization shrinks the bytes, and a scheduler decides how to mix the two phases.

## 4. Softmax

`exp(x)` overflows float32 near 88. Softmax does not change when a constant is subtracted from every
input, so we subtract the maximum. The largest exponent is then 0 and the others can only underflow
to 0, which is the right answer. If every input is `-inf` there is no distribution, and
we throw rather than return NaN.

## 5. RMSNorm

`x / sqrt(mean(x²) + eps) * weight`. Unlike LayerNorm it subtracts no mean and has no bias, so it
needs one reduction instead of two. `eps` sits inside the square root and keeps a zero row finite. On
a GPU this is a parallel reduction followed by a map.

## 6. Rotary position embedding

Attention alone ignores order. RoPE splits each query and key into pairs and rotates pair `i` by
`position · theta^(-2i/d)`. A dot product of two rotated vectors depends only on the difference of
the angles, so attention scores see relative position. `RopeTest.DotProductDependsOnRelativePosition`
checks exactly that.

Two traps:

- **Which elements pair up.** The original Llama code pairs neighbours `(0, 1)`. Hugging Face pairs
  `(i, i + d/2)` and permutes the weights to match. Using the wrong one gives fluent-looking code and
  nonsense output.
- **Precision.** At position 8,000 a float32 angle has an error near 5e-4. We compute angles in double
  and store the sine and cosine as float32. Transformers uses float32 angles, so some of the
  difference at late positions may come from its side.

## 7. Attention with grouped heads

`softmax(q · kᵀ / sqrt(d)) · v`, computed per head over positions up to the query's own. The scale
keeps scores from growing with `d` and saturating the softmax. The mask is a loop bound, not a matrix.

The model has 9 query heads and 3 key/value heads. Three query heads share each key/value head, which
cuts the cache to a third.

The CPU kernel holds one row of scores at a time. That is the same idea as FlashAttention: never
write the full `n × n` score matrix to slow memory. FlashAttention adds tiles over keys and a softmax
that is corrected as each tile arrives, because a GPU's fast memory cannot hold a whole row.

## 8. KV cache

Earlier keys and values never change, because each position sees only the past. Storing them turns a
decode step from reprocessing the whole sequence into processing one token.

Cost per token: `30 layers × 2 × 3 heads × 64 dims × 4 bytes = 46 KB`. The full 8,192-token context
needs 377 MB, more than the BF16 weights. That is why real servers page, share and evict cache.

Two details in the code:

- The cache is paged. Blocks of a few positions come from one shared pool, so sequences of different
  lengths need no contiguous memory. Attention translates position to block, as virtual memory does.
- The length advances only after every layer has written. `truncate` just lowers the length, which is
  what speculative decoding needs when a guess is rejected.

## 9. Weights and number formats

A safetensors file is a length, a JSON header and raw data. We memory-map it, so pages load on first
use, and validate every offset, because a header is untrusted input.

BF16 is the top half of a float32: same range, 8 bits of precision. Widening is a shift, and exact.
So the CPU kernels can read BF16 weights and compute in float32 with the same result to the last
bit, while half as many bytes come from memory. Two details decided whether that was faster. The
rows of this model are short, so the hardware prefetcher keeps starting over, and asking for the row
ahead helps. And a prompt uses each weight many times, so a block of them is widened once and
reused. FP16 has more precision and far less range (largest value 65,504), and its subnormals need
care.

**INT8 and INT4.** Quantization stores `weight = code * scale` with a small integer code. One scale for a
whole matrix would have to fit its largest weight and waste the codes on everything else, so every 32
neighbours in a row share one. A scale takes 16 bits, half a bit per weight.

- The error of rounding is at most half a step, and a step is the largest weight of the group divided
  by 127 or 8. That is about 0.5 percent of a typical weight for INT8 and 8 percent for INT4, which
  is why INT8 is nearly free and INT4 is not.
- INT4 tries a few scales per group and keeps the one with the smallest squared error. A smaller scale
  clips the largest weight but represents the other 31 more finely.
- Only weights are quantized. Activations and arithmetic stay F32: the kernel turns codes into floats in
  registers. With INT4 a group has only 16 possible weights, and an AVX-512 register holds 16 floats,
  so one multiplication scales all of them and a permutation looks them up.
- Prompts gain nothing. They reuse each weight, so arithmetic limits them, not memory. A tile is
  dequantized once and then runs through the F32 kernel.

**Speculative decoding.** Decoding one token reads all weights. Decoding five in one pass reads them only
once, but the later tokens have to be known. So something cheap guesses them, the model runs all guesses
in one batch, and the guesses that it would not have made itself are thrown away with their cache rows.

- The output cannot change. After each position the usual sampler draws a token from the model's own
  logits, with the usual random numbers. A guess only counts if it equals that token, and the first
  wrong one ends the step. The drawn token is then already the right replacement.
- With a random draw, a guess `g` is accepted with probability `p(g)`. The textbook method of rejection
  sampling accepts with `min(1, p(g) / q(g))`, where `q` is how the guess was drawn. Our guesses are not
  random, so `q(g) = 1` and both are the same.
- Tokens per step are one plus the number of right guesses in a row. If each is right with probability
  `a`, `k` guesses give `(1 - a^(k+1)) / (1 - a)`. That is why drafts grow after success and shrink
  after a wrong guess.
- A draft model pays only if it is much cheaper than its target. Text lookup is free, so it can only
  lose the small extra cost of wrong rows.

## 10. Tokenizer

Byte-level BPE starts from bytes and repeatedly joins the adjacent pair learned earliest. Text is
first split into words with the GPT-2 pattern, which we scan by hand because the C++ standard regex
has no Unicode classes. SmolLM also makes every digit its own token.

`encode_word` keeps symbols in a linked list and candidate pairs in a heap: `O(n log n)`. Rescanning
for the best pair is `O(n²)`, which a long run of one character turns into a denial of service.
Stale heap entries are detected when popped instead of being removed.

Two problems that only show up in products:

- A token can end in the middle of a character, so `StreamDecoder` holds bytes back until it is whole.
- If user text could become `<|im_end|>`, a user could fake a turn of the conversation. User text is
  encoded with `ControlTokens::kAsText`.

## 11. Sampling

Temperature divides the logits. Top-k keeps the k best. Top-p keeps the smallest set that reaches
probability p. Then one uniform number walks the cumulative distribution. The C++ standard fixes the
output of `mt19937_64` but not of `uniform_real_distribution`, so we convert bits ourselves and a seed
gives the same draws on Linux and macOS.

## 12. Threads

`ThreadPool` hands out chunks under one mutex. A lock per chunk is fine because chunks take
microseconds or more. Waking a sleeping thread also takes microseconds, so products under 200,000
multiply-adds stay on one thread. That threshold came from comparing 0, 200,000 and 500,000 on this
VM (about 34, 36 and 32 tokens per second), a small gap next to the noise. It should be measured again
on Apple silicon.

## 13. How we know it is right

- **An independent oracle.** Expected values come from PyTorch and Transformers, never from our code.
- **Bounds with a reason.** The matmul test uses the standard error bound for a dot product.
- **Consistency.** Prefilling in chunks of 1, 7 or 39 must give the same logits.
- **Do the tests notice bugs?** Six faults were planted one at a time: a flipped RoPE sign, a mask off
  by one, a wrong epsilon, a wrong position offset, wrong head grouping and a 0.01 percent error in the
  attention scale. Each made at least four tests fail.
- **A second compiler.** Clang rejected a JSON class that GCC accepted, because a type was used before
  it was complete.

## 14. Scheduling prefill and decoding together

Decoding leaves compute idle, because it waits for memory (section 3). Prompt tokens can use that
compute if they share an iteration with the decodes. The price is a longer iteration, which every
decoding user feels. Chunked prefill splits long prompts so that the price stays bounded, and the
scheduler picks the chunk (`src/sched/planner.cpp`).

- **Slack.** Token `n` of a request is due at `first_token + n * target`. A request that ran ahead can
  spend the saved time later. The tightest slack in the batch is the deadline for the iteration.
- **Steps.** A kernel that works on 64-row tiles takes as long for 65 rows as for 128. Rows 66 to 128
  are nearly free, so the best chunk sits just below a step.
- **Why scan instead of binary search?** Binary search assumes that a bigger batch is never faster.
  Kernel switches and misaligned sizes can break that.
- **Starvation.** If decodes are always late, a pure deadline rule never admits prompt tokens. After 16
  such iterations one small chunk goes through anyway.
- **Pure function.** With no clock or device inside, a decision depends only on its arguments. That is
  why thousands of random states can be tested in milliseconds, and why a simulator can use the real
  policy code.

## 15. Simulating a server

- **Open loop.** Requests arrive on their own schedule. A closed loop, where each user waits for an
  answer before asking again, slows its own arrivals down when the server struggles and hides the tail.
- **Goodput, not throughput.** Past saturation a server can stay busy while almost every answer is too
  late. In the simulations goodput collapses once arrivals exceed capacity, although the engine
  processes tokens at full speed.
- **Paired comparisons.** Every policy gets the same requests and the same noise, so differences come
  from the policy.
- **Controls.** The `smooth` profile has no steps to exploit. If the joint policy had won there, the
  simulator would have been wrong.

The first results are sobering, and worth being able to explain: see `docs/scheduling.md`.

## 16. Continuous batching

A static batch runs until its longest request finishes, so short requests wait and empty slots do no
work. Continuous batching rebuilds the batch at every iteration (`src/engine.cpp`).

Prefill and decode rows go through the same matrices in one pass. Linear layers treat rows
independently, so batching changes no result, and each weight read from memory serves every row.
Measured with SmolLM2-135M on the 4-thread VM, 128 prompt and 64 new tokens per request, median of
three runs:

| Concurrent requests | Output tokens per second | Time between tokens |
|---:|---:|---:|
| 1 | 30 | 29 ms |
| 4 | 67 | 46 ms |
| 16 | 99 | 113 ms |

Throughput triples and each user waits four times as long between tokens. That trade is what the
scheduler manages. These rates include prefill, so they are lower than pure decoding rates.

Three design choices to be able to defend:

- **Admission reserves the longest possible output.** Nothing running can hit a full cache, but memory
  for tokens that never come sits idle. The alternative is to admit more and preempt under pressure.
- **First come, first served.** A large request at the head blocks smaller ones. Letting them overtake
  raises utilization and can starve the large one.
- **One thread owns the model.** Other threads only touch a locked queue, so no lock is held while the
  model runs or a callback is active.

## 17. Matrix multiply on a GPU

**Status: this section explains the design. None of it has been measured here yet.**

A GPU runs threads in warps of 32 that execute the same instruction together. Warps are grouped into
blocks, and only the threads of one block can share memory on the chip or wait for each other.

Computing one output element per thread (`naive`) reads the same rows from global memory over and over.
For `M` rows and `N` outputs, each input value is fetched up to `N` times and each weight `M` times. The
fix is the CPU's fix at two levels:

- **Shared memory tile.** A block computes a 64 x 128 patch of the output. It copies the 64 input rows
  and 128 weight rows it needs, 16 columns at a time, and all its threads read that copy.
- **Register tile.** Each thread computes an 8 x 8 patch of that. For one `k` it reads 8 values of `x`
  and 8 of `w`, and does 64 multiply-adds with them. One element at a time would need 128 reads.

Two barriers per step keep this correct. The first waits until the copy is complete before anyone reads
it. The second waits until everyone has finished reading before the next copy overwrites it. Leave out
either and most runs may still look right.

**Why other kernels exist.** The tiled kernel always computes whole 64-row patches. Decoding one
request has one row, so 63 of 64 rows would be wasted. `dot` gives a whole warp to each weight row
instead. Each thread sums every 32nd group of four values, and five shuffle steps add the 32 partial
sums: distance 16, 8, 4, 2, 1. It wastes nothing on missing rows, but it reads the weights again for
every 4 rows, which should make it slow for large batches.

So the fastest kernel should depend on the batch size, and the tiled kernels' time should rise in
steps. That is the premise of the research question.

**Attention without a score matrix.** Softmax seems to need every score before it can start. It does not.
Keep three things while walking over the positions: the largest score so far `m`, the sum of weights
`l = sum(exp(s - m))`, and the same sum over the values. When a new score beats `m`, multiply both sums
by `exp(m_old - m_new)` and go on. Dividing at the end gives the exact softmax average. Two partial
results combine by the same rule, so eight warps can each take every eighth position. This is the idea
that lets FlashAttention keep the scores out of global memory.

**Testing without the hardware.** Kernel source is almost ordinary C++. The tests define the CUDA
keywords for the host, start one CPU thread per CUDA thread and use a real barrier. ThreadSanitizer then
reports a missing `__syncthreads()` as a data race. This proves the logic, and says nothing about speed.

## 18. Prefix cache

Keys and values at a position depend only on the tokens up to that position. Two requests that begin with
the same 480 tokens compute the same 480 rows, so the second can use the first one's.

On this machine, sharing 480 of 512 prompt tokens cut the time to first token from 1,439 ms to 153 ms.
Prefill work fell 16-fold, from 512 rows to 32, but time fell only 9-fold: a batch of 32 rows still reads
every weight once, and that cost is spread over fewer rows. Section 3 explains why.

Three details carry the correctness:

- **Only full blocks are shared.** The last, partly filled block is still being written.
- **The path matters, not just the block.** The same 32 tokens after a different beginning have different
  keys and values. The tree encodes that, because a node is reached only through its parents.
- **The newest token is not cached.** It was sampled but never fed back, so its row does not exist yet.
  A planted bug that ignored this passed the first version of the tests. The fix was a test whose answer
  ends exactly at a block boundary.

## 19. Serving over HTTP

A completed answer needs only a request and a response. Streaming adds *server-sent events*: the response
never states a length, each piece is a line `data: {...}` followed by an empty line, and the stream ends
with `data: [DONE]`.

The design question is who waits for whom.

- **The engine waits for nobody.** It appends each token to the request's own queue and goes on. If it
  wrote to sockets itself, one client on a bad connection would stall the whole batch.
- **Each connection waits for its queue,** with a 100 ms limit, so that it also notices a client that
  hung up. Finding that out matters: an abandoned request would otherwise hold cache memory and a place in
  the batch until its last token.
- **An idle engine sleeps** on a condition variable. The flag that wakes it is cleared *before* the queue
  is checked. Cleared afterwards, a request arriving in between would wait forever.

Overload needs an answer as well. A queue without a limit turns it into ever longer waits, until every
client has given up on the answers being computed. Refusing early with status 503 keeps the accepted
requests fast.

A planted bug that did not cancel abandoned requests passed the first version of the tests. The test
allowed 200 iterations, but the test model's context of 128 tokens ends every request before that. It
now allows 100.

## 20. Attention for long prompts on a GPU

In a prompt of 512 tokens, query rows 480 to 511 all need keys 0 to 479. Computing each row alone reads
those keys 32 times. The tiled kernel reads them once into shared memory and lets 32 rows use them. This
is the same argument as for matrix products in section 17, because scores *are* a matrix product, with a
softmax in the middle.

- **The softmax must work piecewise.** Each row keeps its largest score so far, the sum of weights
  relative to it, and the weighted sum of values. A larger score scales the old sums down.
- **Each row sees one position more than the row before it.** Hidden positions get a score of minus
  infinity, so their weight is exactly zero.
- **Zero times NaN is NaN.** Shared memory starts with arbitrary bits, so unused slots must be cleared even
  though their weight is zero. The emulation starts with zeros and hid this, so one test now leaves NaN
  behind on purpose.
- **An array in the source need not be in registers.** Registers have no addresses, so an index that the
  compiler cannot resolve forces the array into slow memory. `ptxas -v` shows it as a stack frame.

## 21. Measuring a server

`tensorforge-load` sends each request when it is due, even if earlier ones are still waiting, and counts
latency from that moment. A client that waits for an answer before it sends the next request would slow
down together with the server and never show a queue.

On this machine, going from 1 to 4 arrivals per second raised output from 27 to 68 tokens per second,
while goodput fell from 0.68 to zero. Both numbers are correct. Larger batches use the machine better, and
everyone waits longer. That is why a throughput figure without a latency target says little.

With 40 requests, p99 is simply the slowest one. The three seeds disagreed by a factor of three on goodput
at 2 arrivals per second, near the limit of the machine, where small differences in arrival times decide
whether a queue builds up. Conclusions about schedulers will need far more requests than this.

## Questions to practise

1. Decoding is slower per token than prefill on the same hardware. Why, and what are three remedies?
2. Halve the weight precision. What happens to decode speed? To prefill speed?
3. Why can the compiler not vectorize a simple dot-product loop at `-O3`?
4. The cache layout puts position first. Which access pattern does that hurt?
5. Greedy output differs from a reference after 40 tokens. How do you find the cause?
6. What breaks if the KV cache length advances at the start of `forward`?
7. When is `top_p` applied relative to temperature, and does the order matter?
8. Why can a fixed token budget come within a few percent of an oracle, and when would it not?
9. Your simulator says 3 percent and the paper needs 10. What do you measure next?
10. Why does goodput fall, rather than level off, when arrivals exceed capacity?
11. How large should a cache block be? What gets worse at 1 token, and at 1,024?
12. A client disconnects while its request is in the running batch. When are its blocks safe to reuse?
13. Why does an 8 x 8 register tile need fewer shared-memory reads than 64 separate dot products?
14. Remove the second `__syncthreads()` in `linear_tiled`. What goes wrong, and why only sometimes?
15. One request is decoding. Which matrix kernel should run, and what changes at 64 requests?
16. Eight warps each hold a partial softmax. What must each one share so that the block can combine them?
17. Why does timing only the matrix products overstate the gain from choosing kernels?
18. Two identical prompts arrive at the same moment. Does the second one benefit? Should it?
19. Why evict leaves of the prefix tree and never inner nodes?
20. One client reads its stream very slowly. What fills up, in which order, and what bounds it?
21. Why does the server refuse the `logprobs` parameter instead of ignoring it?
22. When is tiled attention slower than one row at a time? How would you find the crossover?
23. Tokens per second went up and goodput went to zero. Explain it to a product manager.

## Build it yourself

In this order, from an empty file, with the existing tests as the judge: `softmax`, `rms_norm`,
`apply_rope`, `attention`, `dot4`, then `ThreadPool::parallel_for`. The last one is the hardest to get
right. Run it under the `tsan` preset.
