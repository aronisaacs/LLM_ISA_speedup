"""Mixed-precision KV fake quantization, step 1: plain int4 (llama.cpp's q4_0 block), and int3 / int2. Post-RoPE, K and V.

The format of the gem5 int4 kernel (KV_compression_simulations ``aron/methods/quantization/int4_attend.h``),
which quantizes its cache with ggml's ``quantize_row_q4_0_ref``: per token and KV head, blocks of 32
features; per block, ``d = max / -8`` with ``max`` the first feature of largest magnitude (signed),
codes ``min(15, floor(x / d + 8.5))`` from the F32 ``d``, ``d`` stored as F16; a feature reads back as
``(code - 8) * d_f16``. 4.5 bits per value (16 code bytes + a 2-byte scale per 32 features).

``bits`` 3 and 2 are our own formats, the same block with fewer code bits (llama.cpp has no such
type): with ``n = 2 ** (bits - 1)``, ``d = max / -n``, codes ``min(2n - 1, floor(x / d + n + 0.5))``,
read back as ``(code - n) * d_f16``; 3.5 and 2.5 bits per value. ``bits=4`` is q4_0 exactly.

Every token is quantized when written (no exact window), as the kernel's cache is. Attention then
runs on the rebuilt values in the model's dtype (bf16), so each value is rounded once more, to bf16
instead of the kernel's F16.

``outliers`` (dynamic FP16 outliers per vector) is the mixed-precision step and is not written yet;
only 0 is accepted.
"""

from __future__ import annotations

import torch

from engine.kv_compress.methods import METHODS, OPTION_VALIDATORS

BLOCK = 32  # QK4_0


def apply(
    tensor: torch.Tensor,
    *,
    layer_idx: int,
    target: str,
    bits: int = 4,
    outliers: int = 0,
    **_unused,
) -> torch.Tensor:
    del layer_idx, _unused
    validate({"bits": bits, "outliers": outliers})
    if target not in {"k", "v"}:
        raise ValueError(f"mixed_precision target must be 'k' or 'v', got {target!r}")
    return block_roundtrip(tensor, int(bits))


def block_roundtrip(tensor: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """Quantize the last dim to q4_0-style blocks of ``bits``-bit codes and read it back, in the input's dtype."""
    half = 1 << (bits - 1)  # 8 for q4_0
    dim = tensor.shape[-1]
    if dim % BLOCK:
        raise ValueError(f"q4_0 needs the last dim to be a multiple of {BLOCK}, got {dim}")
    x = tensor.float().reshape(*tensor.shape[:-1], dim // BLOCK, BLOCK)
    first_largest = x.abs().argmax(dim=-1, keepdim=True)  # first index on ties, as the C loop's strict <
    d = x.gather(-1, first_largest) / -float(half)
    inverse = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    codes = torch.floor(x * inverse + (half + 0.5)).clamp(max=2 * half - 1)  # (int8_t) truncation of a value >= 0.5 is floor
    rebuilt = (codes - half) * d.half().float()
    return rebuilt.reshape(tensor.shape).to(tensor.dtype)


def validate(options: dict) -> None:
    if int(options.get("bits", 4)) not in (2, 3, 4):
        raise ValueError("mixed_precision: bits must be 4 (q4_0), 3 or 2")
    if int(options.get("outliers", 0)) != 0:
        raise ValueError("mixed_precision: outliers are not written yet; only outliers=0")


METHODS["mixed_precision"] = apply
OPTION_VALIDATORS["mixed_precision"] = validate
