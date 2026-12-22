"""Triton versions of TensorForge's main GPU kernels, to compare with the hand-written CUDA ones.

They take the same inputs in the same layout and compute the same results. The functions without a
leading underscore accept torch tensors and launch the kernels.
"""

import os

# Triton 3.10 turns fused multiply-adds off by default. The CUDA kernels use them, and so do these.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
import triton
import triton.language as tl


@triton.jit
def _linear(
    x_ptr,
    w_ptr,
    out_ptr,
    rows,
    in_dim,
    out_dim,
    ROW_TILE: tl.constexpr,
    COLUMN_TILE: tl.constexpr,
    INNER_TILE: tl.constexpr,
    PRECISION: tl.constexpr,
):
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    column = tl.program_id(1) * COLUMN_TILE + tl.arange(0, COLUMN_TILE)
    total = tl.zeros((ROW_TILE, COLUMN_TILE), dtype=tl.float32)
    for start in range(0, in_dim, INNER_TILE):
        inner = start + tl.arange(0, INNER_TILE)
        # Elements outside of the matrices read as zero and add nothing.
        x = tl.load(
            x_ptr + row[:, None] * in_dim + inner[None, :],
            mask=(row[:, None] < rows) & (inner[None, :] < in_dim),
            other=0.0,
        )
        w = tl.load(
            w_ptr + column[:, None] * in_dim + inner[None, :],
            mask=(column[:, None] < out_dim) & (inner[None, :] < in_dim),
            other=0.0,
        )
        if PRECISION == "bf16":
            total = tl.dot(x.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)), total)
        else:
            # Without input_precision, Triton would round F32 inputs to the 19 bits of TF32.
            total = tl.dot(
                x.to(tl.float32), tl.trans(w.to(tl.float32)), total, input_precision=PRECISION
            )
    tl.store(
        out_ptr + row[:, None] * out_dim + column[None, :],
        total,
        mask=(row[:, None] < rows) & (column[None, :] < out_dim),
    )


LINEAR_PRECISIONS = ("ieee", "tf32", "bf16")


def linear(x, weight, *, precision="ieee", row_tile=64):
    """Returns x[rows, in_dim] @ weight[out_dim, in_dim].T in F32.

    ``ieee`` multiplies in F32, as the CUDA kernels do. ``tf32`` and ``bf16`` round the inputs, which
    lets tensor cores do the work. ``x`` is F32. ``weight`` is F32 or BF16.
    """
    if precision not in LINEAR_PRECISIONS:
        raise ValueError(f"unknown precision {precision}")
    rows, in_dim = x.shape
    out_dim = weight.shape[0]
    if weight.shape[1] != in_dim or not (x.is_contiguous() and weight.is_contiguous()):
        raise ValueError("linear needs contiguous matrices with equal inner dimensions")
    out = torch.empty(rows, out_dim, device=x.device, dtype=torch.float32)
    column_tile = 64
    grid = (triton.cdiv(rows, row_tile), triton.cdiv(out_dim, column_tile))
    _linear[grid](
        x,
        weight,
        out,
        rows,
        in_dim,
        out_dim,
        ROW_TILE=row_tile,
        COLUMN_TILE=column_tile,
        INNER_TILE=32,
        PRECISION=precision,
    )
    return out


@triton.jit
def _attention(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    blocks_ptr,
    rows,
    context,
    heads,
    kv_heads,
    head_dim,
    scale,
    BLOCK_TOKENS: tl.constexpr,
    ROW_TILE: tl.constexpr,
    CONTEXT_TILE: tl.constexpr,
    DIM: tl.constexpr,
    PRECISION: tl.constexpr,
):
    head = tl.program_id(1)
    kv_head = head // (heads // kv_heads)
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    dim = tl.arange(0, DIM)
    dim_mask = dim[None, :] < head_dim
    query_mask = (row[:, None] < rows) & dim_mask
    query_offset = (row[:, None] * heads + head) * head_dim + dim[None, :]
    query = tl.load(q_ptr + query_offset, mask=query_mask, other=0.0)
    query_position = context - rows + row
    # Positions after the last query of this tile are visible to none of its rows.
    visible = tl.minimum(context, context - rows + (tl.program_id(0) + 1) * ROW_TILE)

    # A softmax that never sees all scores at once: `largest` is the maximum so far, and `total` and
    # `mixed` are sums of exp(score - largest). When the maximum grows, both are scaled down.
    largest = tl.full((ROW_TILE,), float("-inf"), dtype=tl.float32)
    total = tl.zeros((ROW_TILE,), dtype=tl.float32)
    mixed = tl.zeros((ROW_TILE, DIM), dtype=tl.float32)
    for start in range(0, visible, CONTEXT_TILE):
        position = start + tl.arange(0, CONTEXT_TILE)
        inside = position < visible
        # The cache is paged: a table says where each block of positions is stored.
        block = tl.load(blocks_ptr + position // BLOCK_TOKENS, mask=inside, other=0)
        cache_row = block * BLOCK_TOKENS + position % BLOCK_TOKENS
        cache_offset = (cache_row[:, None] * kv_heads + kv_head) * head_dim + dim[None, :]
        cache_mask = inside[:, None] & dim_mask
        key = tl.load(k_ptr + cache_offset, mask=cache_mask, other=0.0)
        value = tl.load(v_ptr + cache_offset, mask=cache_mask, other=0.0)

        score = tl.dot(query, tl.trans(key), input_precision=PRECISION) * scale
        allowed = inside[None, :] & (position[None, :] <= query_position[:, None])
        score = tl.where(allowed, score, float("-inf"))
        # Position 0 is visible to every row, so `updated` is finite from the first tile on.
        updated = tl.maximum(largest, tl.max(score, 1))
        shrink = tl.exp(largest - updated)
        weight = tl.exp(score - updated[:, None])
        total = total * shrink + tl.sum(weight, 1)
        mixed = tl.dot(weight, value, mixed * shrink[:, None], input_precision=PRECISION)
        largest = updated
    tl.store(out_ptr + query_offset, mixed / total[:, None], mask=query_mask)


def attention(q, k, v, blocks, context, *, block_tokens, precision="ieee"):
    """Causal attention of the newest rows of one sequence over its paged cache.

    ``q`` is [rows, heads, head_dim] and holds the last ``rows`` of ``context`` positions. ``k`` and
    ``v`` are [cache rows, kv_heads, head_dim]. ``blocks`` lists the cache blocks of the sequence as
    int32. ``head_dim`` may be at most 256.
    """
    rows, heads, head_dim = q.shape
    kv_heads = k.shape[1]
    if not 0 < rows <= context or heads % kv_heads != 0 or head_dim > 256:
        raise ValueError("attention: invalid shape")
    if len(blocks) * block_tokens < context or blocks.dtype != torch.int32:
        raise ValueError("attention: blocks must be int32 and cover the context")
    out = torch.empty_like(q)
    row_tile = 16 if rows <= 16 else 64
    grid = (triton.cdiv(rows, row_tile), heads)
    _attention[grid](
        q,
        k,
        v,
        out,
        blocks,
        rows,
        context,
        heads,
        kv_heads,
        head_dim,
        head_dim**-0.5,
        BLOCK_TOKENS=block_tokens,
        ROW_TILE=row_tile,
        CONTEXT_TILE=64,
        # Tiles need a power of two.
        DIM=max(16, triton.next_power_of_2(head_dim)),
        PRECISION=precision,
    )
    return out


@triton.jit
def _rms_norm(x_ptr, weight_ptr, out_ptr, dim, eps, DIM: tl.constexpr):
    offset = tl.arange(0, DIM)
    inside = offset < dim
    row = tl.program_id(0) * dim + offset
    x = tl.load(x_ptr + row, mask=inside, other=0.0)
    scale = tl.rsqrt(tl.sum(x * x, 0) / dim + eps)
    weight = tl.load(weight_ptr + offset, mask=inside, other=0.0)
    tl.store(out_ptr + row, x * scale * weight, mask=inside)


def rms_norm(x, weight, eps):
    """Returns x / sqrt(mean(x^2) + eps) * weight for each row."""
    rows, dim = x.shape
    out = torch.empty_like(x)
    _rms_norm[(rows,)](x, weight, out, dim, eps, DIM=triton.next_power_of_2(dim))
    return out
