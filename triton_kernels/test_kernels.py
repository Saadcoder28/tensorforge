"""Compares the Triton kernels with PyTorch.

On a machine without a GPU, run with TRITON_INTERPRET=1. Triton then executes the kernels on the
CPU, which checks indexing and arithmetic but not the compiled code.
"""

import os

import pytest
import torch

import kernels

if os.environ.get("TRITON_INTERPRET") == "1":
    DEVICE = "cpu"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    pytest.skip("no GPU, and TRITON_INTERPRET is not 1", allow_module_level=True)


def random(*shape, seed):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).to(DEVICE)


@pytest.mark.parametrize("rows, in_dim, out_dim", [(1, 1, 1), (3, 40, 70), (65, 96, 64), (130, 33, 9)])
@pytest.mark.parametrize("weight_type", [torch.float32, torch.bfloat16])
def test_linear(rows, in_dim, out_dim, weight_type):
    x = random(rows, in_dim, seed=1)
    weight = random(out_dim, in_dim, seed=2).to(weight_type)
    expected = (x.double() @ weight.double().T).float()
    bound = x.abs() @ weight.float().abs().T
    # Both factors are rounded to the unit of their format, and the additions need some room. The
    # interpreter computes tf32 in full precision and cannot multiply bf16.
    units = {"ieee": 2.0**-24 * in_dim, "tf32": 2.0**-10, "bf16": 2.0**-7}
    if DEVICE == "cpu":
        del units["bf16"]
    for precision, unit in units.items():
        for row_tile in (32, 64):
            actual = kernels.linear(x, weight, precision=precision, row_tile=row_tile)
            assert ((actual - expected).abs() <= 2.5 * unit * bound + 1e-6).all(), precision


def reference_attention(q, k, v, blocks, context, block_tokens):
    rows, heads, _ = q.shape
    positions = torch.arange(context)
    cache_rows = blocks.cpu()[positions // block_tokens] * block_tokens + positions % block_tokens
    repeat = heads // k.shape[1]
    k, v = (t.cpu()[cache_rows].repeat_interleave(repeat, dim=1).transpose(0, 1) for t in (k, v))
    mask = positions <= torch.arange(context - rows, context)[:, None]
    out = torch.nn.functional.scaled_dot_product_attention(q.cpu().transpose(0, 1), k, v, mask)
    return out.transpose(0, 1).contiguous()


@pytest.mark.parametrize(
    "rows, context, heads, kv_heads, head_dim",
    [(1, 1, 1, 1, 8), (1, 130, 4, 2, 64), (40, 40, 2, 1, 20), (70, 150, 3, 3, 64), (5, 64, 2, 2, 16)],
)
def test_attention(rows, context, heads, kv_heads, head_dim):
    block_tokens = 32
    cache_blocks = 7
    blocks = torch.randperm(cache_blocks, generator=torch.Generator().manual_seed(3))
    blocks = blocks[: -(-context // block_tokens)].to(torch.int32)
    q = 3 * random(rows, heads, head_dim, seed=4)
    # Everything outside of the sequence is NaN, so that reading it shows.
    k, v = (torch.full((cache_blocks * block_tokens, kv_heads, head_dim), torch.nan) for _ in "kv")
    positions = torch.arange(context)
    cache_rows = blocks[positions // block_tokens] * block_tokens + positions % block_tokens
    k[cache_rows] = random(context, kv_heads, head_dim, seed=5).cpu()
    v[cache_rows] = random(context, kv_heads, head_dim, seed=6).cpu()
    k, v, blocks = k.to(DEVICE), v.to(DEVICE), blocks.to(DEVICE)
    actual = kernels.attention(q, k, v, blocks, context, block_tokens=block_tokens)
    expected = reference_attention(q, k, v, blocks, context, block_tokens)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=2e-5)


@pytest.mark.parametrize("rows, dim", [(1, 1), (3, 576), (5, 33)])
def test_rms_norm(rows, dim):
    x, weight = random(rows, dim, seed=7), random(dim, seed=8)
    expected = x * torch.rsqrt(x.square().mean(1, keepdim=True) + 1e-5) * weight
    torch.testing.assert_close(kernels.rms_norm(x, weight, 1e-5), expected, rtol=0, atol=3e-6)


def test_rejects_wrong_shapes():
    x = random(2, 8, seed=1)
    with pytest.raises(ValueError):
        kernels.linear(x, random(3, 7, seed=2))
    with pytest.raises(ValueError):
        kernels.linear(x, random(3, 8, seed=2), precision="fp8")
    q = random(2, 3, 8, seed=1)
    blocks = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    with pytest.raises(ValueError):
        kernels.attention(q, q, q, blocks, 33, block_tokens=32)
