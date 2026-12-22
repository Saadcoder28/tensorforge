# Interview preparation

Questions this project invites, with short answers to check yourself against. Answer aloud first. Section
numbers refer to [LEARNING_NOTES.md](../LEARNING_NOTES.md).

**What may be claimed today.** The CPU engine, server, scheduler simulator and their tests are real and
measured. The CUDA and Triton kernels are written and compiled, and have **never run on a GPU**. There is no
GPU speed, no comparison with vLLM and no research result. Say so before you are asked.

## Defending the project

**1. In one minute, what is it?**
An LLM inference engine written from the kernels up in C++, with a paged cache, continuous batching and an
OpenAI-compatible server. It asks whether the batch and the GPU kernels should be chosen together.

**2. FlashDecoding++ chooses kernels by batch size, and SLOWEAVE sizes chunks from a profiled table. What is left?**
The first takes the batch as given, and the second does not choose kernels. Searching both at once is
the difference. It may be worth little, which is why an oracle test comes first.

**3. Why not round every chunk to a multiple of 64 and stop there?**
Perhaps that is the answer. In simulations a tuned, aligned budget came within 3 percent of the oracle. It
is a baseline for that reason. It loses if the budget is badly tuned or the load changes.

**4. How do you know the gain does not come from slow kernels of your own?**
cuBLAS is one of the variants for every policy, and the custom kernels must reach 60 percent of its speed
before the comparison counts.

**5. The oracle shows 12 percent and your policy 4. Where did the rest go?**
Wrong predictions, or choices that the policy cannot make. Give the policy the exact latencies. If it catches
up, the model is at fault. If not, the search is.

**6. The simulator says 3 percent and you need 10. What next?**
Measure real latency tables, because the profiles were invented. If the oracle still gains less than 10
percent, stop. Changing the threshold afterwards would make the test worthless.

**7. How can you test CUDA code without a GPU?**
The kernel source also compiles for the host, with one thread per CUDA thread and a real barrier. That finds
wrong indices, and missing barriers as data races. It finds nothing about speed, the real memory model
or the driver calls (section 17).

## Kernels and hardware

**8. Why is decoding slower per token than prefill, and what helps?**
One token uses each weight once, so memory bandwidth limits it. Prefill reuses each weight for every row.
Remedies: batch requests, shrink the weights, guess several tokens at once (section 3).

**9. Derive the arithmetic intensity of a linear layer.**
`n` rows do `2 n` operations per weight. With 4-byte weights that is `n / 2` operations per byte, as long as
the weights dominate the traffic.

**10. Halve the weight precision. What changes?**
Decoding can approach twice the speed, until something else limits it. Here BF16 gave 1.3 to 1.4 times.
Prefill hardly changes on the CPU, because the arithmetic is the same.

**11. Why does the compiler not vectorize a dot product at `-O3`?**
Floating-point addition is not associative. Splitting one sum into lanes changes the rounding, which needs
permission (section 2).

**12. Why does an 8 x 8 register tile need fewer reads?**
For each `k`, 8 values of `x` and 8 of `w` give 64 products: 16 reads. Separate dot products need 128.

**13. Going from 256 to 257 rows makes a kernel much slower. Why?**
With 64-row tiles it needs five tiles of rows instead of four, and the last does one useful row out of 64.
Up to 25 percent more work, if the blocks were already filling the GPU.

**14. Remove the second `__syncthreads()` in `linear_tiled`. What goes wrong?**
A fast thread overwrites the shared tile while others still read it. It depends on timing, so most runs
look right.

**15. One request decodes. Which matrix kernel should run, and at 64 requests?**
Expected: `dot` for one row, because a tiled kernel wastes 63 of 64. Expected: `tiled_64` for 64 rows, because
it reads the weights once. Neither has been measured.

**16. Eight warps each hold a partial softmax. What must they share?**
The largest score, the sum of weights relative to it, and the weighted sum of values. Rescale each to the
overall maximum, then add.

**17. When is tiled attention slower than one row at a time?**
With few query rows or little context, when copying tiles costs more than reuse saves. Time both over
rows and context, and switch where the curves cross.

**18. High GPU utilization, but few useful operations. How?**
Utilization only says that some kernel was running. During decoding it mostly waits for memory.

**19. Why does timing only matrix products overstate the gain from choosing kernels?**
Attention and the rest take the same time under every choice. Adding a constant to both sides shrinks the
ratio.

**20. What does Triton take over from the CUDA programmer, and what not?**
Barriers, warps and placement in shared memory. Not the tile sizes or the algorithm (section 22).

## Cache, batching and server

**21. How large is the cache per token?**
`layers x 2 x kv_heads x head_dim x bytes`. For SmolLM2-135M in F32: 30 x 2 x 3 x 64 x 4 = 46 KB, or 377 MB
for 8,192 tokens.

**22. How large should a cache block be?**
At 1 token the block lists and the prefix tree get long. At 1,024, half a block is wasted per sequence on
average and only long prefixes are shared. The default is 32.

**23. The cache stores position first. What does that hurt?**
Reading one head over all positions, as attention does, jumps over the other heads. In return a position
is written in one piece and blocks can sit anywhere.

**24. What breaks if the cache length advances at the start of `forward`?**
If the pass fails, the cache claims rows that were never written. The next pass attends to garbage.

**25. Two identical prompts arrive together. Does the second one benefit?**
No. A prompt is shared once its prefill has finished. Merging both prefills would help, at the price of
requests that depend on each other.

**26. Why evict leaves of the prefix tree and never inner nodes?**
A node is reached through its parents. Without them its block could never be found again.

**27. A client disconnects during a batch. When may its blocks be reused?**
After the iteration that uses them. The engine cancels between iterations, on the thread that runs the
model.

**28. One client reads its stream very slowly. What fills up?**
The socket buffers, then the request's own queue, which its token limit bounds. The engine never waits for
it.

**29. Preempt a request: copy its cache to the host, or compute it again?**
Both costs grow with its length `n`. Copying also has a fixed cost, so it wins beyond
`fixed / (1 / prefill_rate - bytes_per_token / bandwidth)`, if that is positive. Measure the
rate and the bandwidth under load. This is not implemented.

**30. Why refuse `logprobs` instead of ignoring it?**
Ignoring it changes the meaning of the answer without telling anyone.

## Decoding

**31. Does speculative decoding change the output?**
Not here. The usual sampler draws every token from the model's own logits, and a guess only counts if it
equals that token (section 9).

**32. Why did a smaller draft model give no speedup?**
It takes half as long per token as its target. Even good guesses then cost about what they save.

**33. Why is INT4 so much worse than INT8 here?**
Its steps are 16 times coarser. This model is small, and small models are known to suffer more. Perplexity
rose from 22.5 to 28.3, against 22.54 for INT8.

**34. Does the order of temperature and `top_p` matter?**
Yes. Temperature changes the probabilities, so it changes which tokens reach `p`. Here temperature
comes first.

**35. Greedy output differs from a reference after 40 tokens. How do you find the cause?**
Feed both the same tokens and compare logits, not text. If they differ by rounding, two tokens were
nearly tied. If they differ by more, compare layer by layer until the first difference.

## Measurement

**36. Why can throughput rise while goodput falls?**
Larger batches use the machine better and make everyone wait. On the CPU, going from 1 to 4 arrivals per
second raised output from 27 to 68 tokens per second and cut goodput from 0.68 to zero.

**37. Why does goodput fall, instead of levelling off, beyond capacity?**
The queue keeps growing, so almost every request waits too long. The work is done and comes too late.

**38. Why is a closed-loop load generator misleading?**
It waits for answers before it sends more, so a slow server receives less load and its queue never shows.

**39. What must match before comparing with vLLM?**
GPU, driver, model, precision, requests with their arrival times, output lengths, latency targets and cache
memory. Prefix caching must be on or off in both.

## Write these again from an empty file

The matrix kernel with tiles, the running softmax, the block allocator with reference counts, and the search
for the chunk. Most questions above come back to these four.
