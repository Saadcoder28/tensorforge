"""Times the Triton kernels on the same shapes and loads as tensorforge-profile.

usage: python benchmark.py MODEL_DIR [--op linear|attention] [--rounds N] [--rehearse]

Prints the CSV of tensorforge-profile, so rows of both can go into one file. ``torch`` is PyTorch's
matrix product, which calls cuBLAS. Comparing it with the ``cublas`` rows of tensorforge-profile shows
whether the two programs measure alike. --rehearse runs a few small points, also without a GPU if
TRITON_INTERPRET is 1, and its times mean nothing.
"""

import argparse
import json
import pathlib
import statistics
import time

import torch

import kernels

SAMPLE_SECONDS = 2e-4
BLOCK_TOKENS = 32


def sample(points, rounds, synchronize):
    """Times each function `rounds` times in turn. Returns (p10, median, p90) seconds per call."""

    def seconds(function, calls):
        synchronize()
        start = time.perf_counter()
        for _ in range(calls):
            function()
        synchronize()
        return time.perf_counter() - start

    calls = []
    for function in points:
        function()  # Compiles the kernel.
        count = 1
        while seconds(function, count) < SAMPLE_SECONDS:
            count *= 2
        calls.append(count)
    samples = [[] for _ in points]
    for _ in range(rounds):
        for function, count, times in zip(points, calls, samples):
            times.append(seconds(function, count) / count)
    results = []
    for times in samples:
        times.sort()
        p10, p90 = (times[round(q * (len(times) - 1))] for q in (0.1, 0.9))
        results.append((p10, statistics.median_high(times), p90))
    return results


def linear_shapes(config, head_dim):
    """The matrix products of all layers as {(in_dim, out_dim): calls}."""
    hidden, inner = config["hidden_size"], config["intermediate_size"]
    heads = config["num_attention_heads"]
    query = heads * head_dim
    kv = config.get("num_key_value_heads", heads) * head_dim
    shapes = {}
    for shape in ((hidden, query), (hidden, kv), (hidden, kv), (query, hidden)) + (
        (hidden, inner),
        (hidden, inner),
        (inner, hidden),
    ):
        shapes[shape] = shapes.get(shape, 0) + config["num_hidden_layers"]
    return shapes


def linear_points(config, head_dim, device, rehearse):
    rows = [1, 2, 4, 8, 16, 32, 48, 63]
    for edge in range(64, 2049, 64):
        rows += [edge, edge + 1] if edge < 2048 else [edge]
    if rehearse:
        rows = [1, 65]
    # The interpreter has no bf16 products.
    precisions = [p for p in kernels.LINEAR_PRECISIONS if device == "cuda" or p != "bf16"]
    for (in_dim, out_dim), calls in linear_shapes(config, head_dim).items():
        x = torch.randn(max(rows), in_dim, device=device)
        weight = torch.randn(out_dim, in_dim, device=device)
        compact = weight.to(torch.bfloat16)
        for count in rows:
            part = x[:count]
            key = f"{in_dim},{out_dim},{calls},{count}"
            yield f"torch,{key}", lambda part=part, w=weight: torch.nn.functional.linear(part, w)
            for precision in precisions:
                # BF16 weights are read from memory as BF16, which is half of their point.
                w = compact if precision == "bf16" else weight
                yield (
                    f"triton_{precision},{key}",
                    lambda part=part, w=w, precision=precision: kernels.linear(
                        part, w, precision=precision
                    ),
                )


def attention_points(config, head_dim, device, rehearse):
    heads = config["num_attention_heads"]
    kv_heads = config.get("num_key_value_heads", heads)
    contexts = (128,) if rehearse else (128, 512, 1024, 2048, 4096)
    row_counts = (1, 32) if rehearse else (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
    cache_blocks = max(contexts) // BLOCK_TOKENS
    q = torch.randn(max(row_counts), heads, head_dim, device=device)
    k, v = (
        torch.randn(cache_blocks * BLOCK_TOKENS, kv_heads, head_dim, device=device)
        for _ in range(2)
    )
    blocks = torch.randperm(cache_blocks, device=device).to(torch.int32)
    for context in contexts:
        for rows in row_counts:
            if rows > context:
                continue
            yield (
                f"triton,1,{rows},{context}",
                lambda rows=rows, context=context: kernels.attention(
                    q[:rows], k, v, blocks, context, block_tokens=BLOCK_TOKENS
                ),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", type=pathlib.Path, help="directory with a config.json")
    parser.add_argument("--op", choices=("linear", "attention"), default="linear")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--rehearse", action="store_true")
    arguments = parser.parse_args()
    if not torch.cuda.is_available() and not arguments.rehearse:
        parser.error("no GPU. --rehearse runs without one")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    synchronize = torch.cuda.synchronize if device == "cuda" else lambda: None

    config = json.loads((arguments.model / "config.json").read_text())
    head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    make_points = linear_points if arguments.op == "linear" else attention_points
    names, points = zip(*make_points(config, head_dim, device, arguments.rehearse))
    timings = sample(points, 1 if arguments.rehearse else arguments.rounds, synchronize)
    name = torch.cuda.get_device_name() if device == "cuda" else "CPU, rehearsal only"
    print(f"# {name}, torch {torch.__version__}, {arguments.rounds} rounds")
    columns = "in_dim,out_dim,calls,rows" if arguments.op == "linear" else "sequences,rows,context"
    print(f"kernel,{columns},median_us,p10_us,p90_us")
    for label, (p10, median, p90) in zip(names, timings):
        print(f"{label},{1e6 * median:.4f},{1e6 * p10:.4f},{1e6 * p90:.4f}")


if __name__ == "__main__":
    main()
