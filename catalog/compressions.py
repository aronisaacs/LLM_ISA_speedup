"""kv.pipeline dicts used by run files.

Each helper returns {"pipeline": [one step]}. Dense is an empty pipeline.
Layer lists stay here so a run can say sparsify_nm([20], []) without copying JSON.
"""

from __future__ import annotations

from typing import Any


DENSE: dict[str, Any] = {"pipeline": []}


def _step(method: str, k_layers, v_layers, **kwargs) -> dict[str, Any]:
    payload = {"method": method, "k_layers": k_layers, "v_layers": v_layers}
    payload.update(kwargs)
    return {"pipeline": [payload]}


def sparsify_nm(k_layers="all", v_layers="all"):
    """Keep the 4 largest-magnitude values in each tile of 8. The ratio is fixed."""
    return _step("sparsify_nm", k_layers, v_layers)


def checksparse_l1(k_layers="all", v_layers="all", tile=8, prune_pct=50):
    """Zero the weakest L1 tiles of each KV head (checksparse, per head)."""
    return _step("checksparse_l1", k_layers, v_layers, tile=tile, prune_pct=prune_pct)


def checksparse_row(k_layers="all", v_layers="all", tile=8, prune_pct=50):
    """Zero the weakest L1 tiles across all KV heads of each token (checksparse, per token)."""
    return _step("checksparse_row", k_layers, v_layers, tile=tile, prune_pct=prune_pct)


def vector_compress(k_layers="all", v_layers="all", threshold=0.0, prune_pct=None, recent_window=0,
                    rescale="none"):
    """Zero weak scalars. ``prune_pct`` drops that percent; otherwise ``|x| < threshold``.

    ``recent_window`` > 0: the newest that many tokens stay exact and each token is compressed when it
    leaves the window (engine/kv_compress/cache.py); 0 writes no key, the identity of earlier runs.
    ``rescale`` (vector_compress.py): "none" writes no key, the identity of earlier runs.
    """
    window = {"recent_window": int(recent_window)} if recent_window else {}
    if rescale != "none":
        window["rescale"] = rescale
    if prune_pct is not None:
        pct = int(prune_pct) if float(prune_pct).is_integer() else float(prune_pct)  # 37.5 stays 37.5
        return _step("vector_compress", k_layers, v_layers, prune_pct=pct, **window)
    return _step("vector_compress", k_layers, v_layers, threshold=threshold, **window)


def vector_compress_pair(k_layers="all", v_layers="all", prune_pct=50):
    """Sparsify keys by RoPE-pair magnitude and values by per-scalar magnitude.

    A key pairs feature ``i`` with feature ``i + head_dim // 2``. Pair magnitude
    is ``a² + b²``. ``prune_pct`` zeros the weakest that percent of pairs.
    Values use the same per-scalar sparsification as ``vector_compress``.
    """
    return _step("vector_compress_pair", k_layers, v_layers, prune_pct=int(prune_pct))


def quantize(k_layers="all", v_layers="all", bits=8, group=32):
    """Symmetric int8 or int4, one absmax scale per group of 32. Post-RoPE.

    Values group features inside a token. Keys group tokens inside a feature
    across the cache. A short tail stays full precision until the group fills.
    The sweep climber walks 8 bits, then 4.
    """
    return _step("quantize", k_layers, v_layers, bits=int(bits), group=int(group))


def mixed_precision(k_layers="all", v_layers="all", query_int8=False):
    """int4 KV as llama.cpp's q4_0 block plus one int8 outlier per block (5-bit position, on the block scale).

    Per token and KV head, 32 features per block; 4.91 bits per value packed, 5.0 as the gem5 kernel
    stores it. Post-RoPE, every token quantized when written (no exact window), no calibration.
    ``bits`` and ``block_outliers`` are written so the reported runs keep their identity.
    ``query_int8`` also rounds every attention layer's query to int8 per 32 features (DQ4ODOT); written
    only when on.
    """
    extra = {"query_int8": True} if query_int8 else {}
    return _step("mixed_precision", k_layers, v_layers, bits=4, block_outliers=1, **extra)


SPARSIFY_48 = sparsify_nm("all", "all")
CHECKSPARSE_L1_50 = checksparse_l1("all", "all", tile=8, prune_pct=50)
