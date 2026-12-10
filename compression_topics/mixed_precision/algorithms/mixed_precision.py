"""Mixed-precision KV fake quantization: int4 blocks (llama.cpp's q4_0) plus one int8 outlier per block. Post-RoPE, K and V.

Per token and KV head, blocks of 32 features ``x[0..31]`` (Aron, 2026-12-06/07; the format the gem5
kernel uses, whose write path matches this code bit for bit):

1. Outlier: ``j`` = the first index of largest ``|x|``.
2. Rest: ``x`` with ``x[j]`` set to 0.
3. Scale: ``d = m / -8`` with ``m`` the signed rest value of largest magnitude (first index on ties), as
   q4_0; then ``|d|`` grows to ``|x[j]| / 127`` (sign kept) if smaller, so the int8 code never clips
   (CodeLlama layer-0 V has outliers above 16x the second-largest value). ``d`` is stored as F16.
4. Codes: ``min(15, floor(rest / d + 8.5))`` from the F32 ``d``, as ``quantize_row_q4_0_ref``; slot
   ``j`` holds 8 (reads back 0).
5. Outlier code: ``o = clamp(floor(x[j] / d_f16 + 0.5), -127, 127)``.
6. Read back: ``(code - 8) * d_f16``, and ``o * d_f16`` at ``j``.

Bits per value: 4 + (16 + 8 + 5) / 32 = 4.91 packed exactly, 5.0 as the kernel stores it (16 code
bytes + 4 metadata bytes per block). Every token is quantized when written (no exact window, no
calibration). Attention then runs on the rebuilt values in the model's dtype (bf16), so each value
is rounded once more, to bf16 instead of the kernel's F16.

``query_int8`` (for the DQ4ODOT kernel, Aron 2026-12-10): the post-RoPE query of every attention layer is
also rounded to int8, per block of 32 features with an F32 scale (``query_int8_roundtrip``). Off by default,
so earlier runs keep their identity.
"""

from __future__ import annotations

import torch

from engine.kv_compress.methods import METHODS, OPTION_VALIDATORS, QUERY_TRANSFORMS

BLOCK = 32  # QK4_0
BITS_PER_VALUE = 4 + (16 + 8 + 5) / BLOCK  # codes, F16 scale, int8 outlier, 5-bit position
BITS_PER_VALUE_STORED = 5.0  # 20 bytes per 32 values


def apply(tensor: torch.Tensor, *, layer_idx: int, target: str, bits: int = 4, block_outliers: int = 1,
          query_int8: bool = False, **_unused) -> torch.Tensor:
    del layer_idx, query_int8, _unused
    validate({"bits": bits, "block_outliers": block_outliers})
    if target not in {"k", "v"}:
        raise ValueError(f"mixed_precision target must be 'k' or 'v', got {target!r}")
    rebuilt, _ = _roundtrip(tensor)
    return rebuilt


def block_roundtrip(tensor: torch.Tensor) -> torch.Tensor:
    """Quantize the last dim to int4 + 1 int8 blocks and read it back, in the input's dtype."""
    return _roundtrip(tensor)[0]


def outlier_clip_rate(tensor: torch.Tensor) -> float:
    """Share of outliers whose int8 code saturates at +-127 (diagnostic; only F16 rounding of d can cause it)."""
    return _roundtrip(tensor)[1]


def _roundtrip(tensor: torch.Tensor) -> tuple[torch.Tensor, float]:
    dim = tensor.shape[-1]
    if dim % BLOCK:
        raise ValueError(f"q4_0 needs the last dim to be a multiple of {BLOCK}, got {dim}")
    x = tensor.float().reshape(*tensor.shape[:-1], dim // BLOCK, BLOCK)
    slot = x.abs().argmax(dim=-1, keepdim=True)  # first index on ties
    outlier = x.gather(-1, slot)
    rest = x.scatter(-1, slot, 0.0)
    first_largest = rest.abs().argmax(dim=-1, keepdim=True)  # first index on ties, as the C loop's strict <
    d = rest.gather(-1, first_largest) / -8.0
    need = outlier.abs() / 127.0  # the scale grows until the outlier fits in int8 (also when the rest is all zero)
    d = torch.where(d.abs() < need, need * torch.where(d < 0, -1.0, 1.0), d)
    inverse = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    codes = torch.floor(rest * inverse + 8.5).clamp(max=15)  # (int8_t) truncation of a value >= 0.5 is floor
    d16 = d.half().float()
    rebuilt = (codes - 8) * d16
    raw = torch.floor(outlier / torch.where(d16 != 0, d16, torch.ones_like(d16)) + 0.5)
    raw = torch.where(d16 != 0, raw, torch.zeros_like(raw))
    clipped = (raw.abs() > 127).float().mean().item()
    rebuilt = rebuilt.scatter(-1, slot, raw.clamp(-127, 127) * d16)
    return rebuilt.reshape(tensor.shape).to(tensor.dtype), clipped


def query_int8_roundtrip(query: torch.Tensor) -> torch.Tensor:
    """The query as DQ4ODOT reads it: int8 per block of 32 features (per token and head), read back.

    As llama.cpp's ``quantize_row_q8_0_ref`` but with the scale kept in F32: ``d = amax / 127``,
    ``q = roundf(x / d)`` (ties away from zero), 0 for an all-zero block. Read back as ``q * d`` in the
    input's dtype.
    """
    dim = query.shape[-1]
    if dim % BLOCK:
        raise ValueError(f"int8 query blocks need the last dim to be a multiple of {BLOCK}, got {dim}")
    x = query.float().reshape(*query.shape[:-1], dim // BLOCK, BLOCK)
    d = x.abs().amax(dim=-1, keepdim=True) / 127.0
    inverse = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    scaled = x * inverse
    q = torch.sign(scaled) * torch.floor(scaled.abs() + 0.5)  # roundf
    return (q * d).reshape(query.shape).to(query.dtype)


def query_transform(*, query_int8: bool = False, **_unused):
    """With ``query_int8``, every attention layer's post-RoPE query is rounded to int8 (DQ4ODOT's K·Q)."""
    return query_int8_roundtrip if query_int8 else None


def validate(options: dict) -> None:
    """Only the reported format. The spec still carries bits=4, block_outliers=1, so the reported runs keep their identity."""
    if int(options.get("bits", 4)) != 4 or int(options.get("block_outliers", 1)) != 1:
        raise ValueError("mixed_precision: only int4 + 1 int8 outlier per block (bits=4, block_outliers=1)")
    if not isinstance(options.get("query_int8", False), bool):
        raise ValueError("mixed_precision: query_int8 must be true or false")


METHODS["mixed_precision"] = apply
OPTION_VALIDATORS["mixed_precision"] = validate
QUERY_TRANSFORMS["mixed_precision"] = query_transform
