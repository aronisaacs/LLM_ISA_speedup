"""Mixed-precision KV fake quantization: plain int4 (llama.cpp's q4_0 block), int3 / int2, and per-block int8 outliers. Post-RoPE, K and V.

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

``block_outliers`` (mixed precision; Aron, 2026-12-06): per block, the k values of largest magnitude
(first index on ties) are stored apart as int8 codes on the block's own scale, each with a 5-bit
position; their slots hold the code for 0. The scale then comes from the largest remaining value, so
the other 32 - k values get finer steps. The scale grows only as far as the int8 code needs:
``|d| = max(|largest remaining| / n, max |outlier| / 127)`` (sign as q4_0's), so an outlier never clips
(Aron, 2026-12-06: CodeLlama layer-0 V has outliers above 16x the second-largest value). A feature
reads back as ``(code - n) * d_f16``, plus ``o * d_f16`` at an outlier's position,
``o = clamp(floor(x / d_f16 + 0.5), -127, 127)``. Bits per value: ``bits + (16 + 13 k) / 32``.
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
    block_outliers: int = 0,
    **_unused,
) -> torch.Tensor:
    del layer_idx, _unused
    validate({"bits": bits, "block_outliers": block_outliers})
    if target not in {"k", "v"}:
        raise ValueError(f"mixed_precision target must be 'k' or 'v', got {target!r}")
    return block_roundtrip(tensor, int(bits), int(block_outliers))


def bits_per_value(bits: int, block_outliers: int = 0) -> float:
    """Codes, the F16 scale, and per outlier an int8 code and a 5-bit position, per value."""
    return bits + (16 + 13 * block_outliers) / BLOCK


def block_roundtrip(tensor: torch.Tensor, bits: int = 4, block_outliers: int = 0) -> torch.Tensor:
    """Quantize the last dim to q4_0-style blocks of ``bits``-bit codes and read it back, in the input's dtype."""
    rebuilt, _ = _roundtrip(tensor, bits, block_outliers)
    return rebuilt


def outlier_clip_rate(tensor: torch.Tensor, bits: int, block_outliers: int) -> float:
    """Share of outliers whose int8 code saturates at +-127 (diagnostic; only F16 rounding of d can cause it)."""
    _, clipped = _roundtrip(tensor, bits, block_outliers)
    return clipped


def _roundtrip(tensor: torch.Tensor, bits: int, block_outliers: int) -> tuple[torch.Tensor, float]:
    half = 1 << (bits - 1)  # 8 for q4_0
    dim = tensor.shape[-1]
    if dim % BLOCK:
        raise ValueError(f"q4_0 needs the last dim to be a multiple of {BLOCK}, got {dim}")
    x = tensor.float().reshape(*tensor.shape[:-1], dim // BLOCK, BLOCK)
    rest, slots = x, None
    if block_outliers:
        slots = x.abs().argsort(dim=-1, descending=True, stable=True)[..., :block_outliers]
        rest = x.scatter(-1, slots, 0.0)
    first_largest = rest.abs().argmax(dim=-1, keepdim=True)  # first index on ties, as the C loop's strict <
    d = rest.gather(-1, first_largest) / -float(half)
    if block_outliers:  # the scale grows until the largest outlier fits in int8 (also when the rest is all zero)
        need = x.gather(-1, slots).abs().amax(-1, keepdim=True) / 127.0
        d = torch.where(d.abs() < need, need * torch.where(d < 0, -1.0, 1.0), d)
    inverse = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    codes = torch.floor(rest * inverse + (half + 0.5)).clamp(max=2 * half - 1)  # (int8_t) truncation of a value >= 0.5 is floor
    d16 = d.half().float()
    rebuilt = (codes - half) * d16
    clipped = 0.0
    if block_outliers:
        raw = torch.floor(x.gather(-1, slots) / torch.where(d16 != 0, d16, torch.ones_like(d16)) + 0.5)
        raw = torch.where(d16 != 0, raw, torch.zeros_like(raw))
        clipped = (raw.abs() > 127).float().mean().item()
        rebuilt = rebuilt.scatter(-1, slots, raw.clamp(-127, 127) * d16)
    return rebuilt.reshape(tensor.shape).to(tensor.dtype), clipped


def validate(options: dict) -> None:
    if int(options.get("bits", 4)) not in (2, 3, 4):
        raise ValueError("mixed_precision: bits must be 4 (q4_0), 3 or 2")
    if int(options.get("block_outliers", 0)) not in (0, 1, 2):
        raise ValueError("mixed_precision: block_outliers must be 0, 1 or 2")


METHODS["mixed_precision"] = apply
OPTION_VALIDATORS["mixed_precision"] = validate
