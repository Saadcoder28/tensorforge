"""Compiles every Triton kernel for an NVIDIA GPU, without needing one.

usage: python compile_kernels.py [ARCHITECTURE]    (default 89, for the RTX 6000 Ada and L40S)

Checks what Triton's interpreter cannot: that the compiler accepts the kernels, and which instructions
it uses. Prints how many multiplications run on ordinary cores (fma) and on tensor cores (mma), and the shared
memory of a block.
"""

import re
import sys

import kernels  # Before Triton, because it sets an option.
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile

LINEAR = {
    "x_ptr": "*fp32",
    "w_ptr": "*fp32",
    "out_ptr": "*fp32",
    "rows": "i32",
    "in_dim": "i32",
    "out_dim": "i32",
}
ATTENTION = {
    **dict.fromkeys(("q_ptr", "k_ptr", "v_ptr", "out_ptr"), "*fp32"),
    "blocks_ptr": "*i32",
    **dict.fromkeys(("rows", "context", "heads", "kv_heads", "head_dim"), "i32"),
    "scale": "fp32",
}
RMS_NORM = {
    "x_ptr": "*fp32",
    "weight_ptr": "*fp32",
    "out_ptr": "*fp32",
    "dim": "i32",
    "eps": "fp32",
}


def variants():
    for precision in kernels.LINEAR_PRECISIONS:
        yield (
            f"linear {precision}",
            kernels._linear,
            LINEAR,
            {"ROW_TILE": 64, "COLUMN_TILE": 64, "INNER_TILE": 32, "PRECISION": precision},
        )
    for row_tile in (16, 64):
        yield (
            f"attention {row_tile}",
            kernels._attention,
            ATTENTION,
            {
                "BLOCK_TOKENS": 32,
                "ROW_TILE": row_tile,
                "CONTEXT_TILE": 64,
                "DIM": 64,
                "PRECISION": "ieee",
            },
        )
    yield "rms_norm", kernels._rms_norm, RMS_NORM, {"DIM": 1024}


def main():
    architecture = int(sys.argv[1]) if len(sys.argv) > 1 else 89
    target = GPUTarget("cuda", architecture, 32)
    print(f"{'kernel':<16}{'fma':>6}{'mma':>13}{'shared bytes':>14}")
    for name, kernel, signature, constants in variants():
        types = {**signature, **dict.fromkeys(constants, "constexpr")}
        compiled = compile(ASTSource(kernel, types, constants), target=target)
        ptx = compiled.asm["ptx"]
        print(
            f"{name:<16}{len(re.findall('fma', ptx)):>6}{len(re.findall('mma', ptx)):>13}"
            f"{compiled.metadata.shared:>14}"
        )


if __name__ == "__main__":
    main()
