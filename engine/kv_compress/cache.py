"""Route cache updates through registered compression and after-append hooks.

Methods own reconstruction and completion of groups spanning updates. The cache
owns dispatch, layer selection, absolute positions and dense-byte observations.

With ``kv.dense_keys`` (sink + window, window.py) the cache stores new tokens as they are and marks the layer;
the attention compresses the cache it reads. Otherwise new tokens are compressed before they are stored, and the
prompt's own attention reads them compressed unless ``prompt_attention`` is "dense".
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from engine.kv_compress.methods import AFTER_APPEND
from engine.kv_compress import metrics
from engine.kv_compress.pipeline import compress_kv
from engine.kv_compress.rope import RopeTables
from engine.kv_compress.spec import KvSpec, LayerSelection

_original_update: Callable[..., Any] | None = None


def patch_cache_update(spec: KvSpec, rope: RopeTables | None = None) -> Callable[[], None]:
    """Wrap ``Cache.update`` so new K/V pass through ``spec`` before they are stored.

    ``rope`` is forwarded to each compression method. Returns a zero-arg uninstall function.
    """
    from transformers.cache_utils import Cache

    global _original_update
    saved = _original_update
    if saved is None:
        saved = Cache.update
        _original_update = saved
    previous = Cache.update

    def update_dense(self, key_states, value_states, layer_idx, *args, **kwargs):
        from engine.kv_compress.window import PENDING

        metrics.observe(key_states, value_states, layer_idx, spec)
        PENDING.add(layer_idx)
        return saved(self, key_states, value_states, layer_idx, *args, **kwargs)

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        start = _seq_length(self, layer_idx)
        end = start + key_states.shape[-2]
        metrics.observe(key_states, value_states, layer_idx, spec)
        exact = (key_states, value_states)
        key_states, value_states = compress_kv(key_states, value_states, layer_idx, spec, seq_start=start, rope=rope)
        keys, values = saved(self, key_states, value_states, layer_idx, *args, **kwargs)
        _after_append(keys, values, layer_idx, spec, start, end, rope)
        if _dense_prompt(spec, start, exact[0]):
            # The cache keeps the compressed prompt; only this first call attends to it exactly.
            return exact
        return keys, values

    Cache.update = update_dense if spec.dense_keys is not None else update

    def uninstall() -> None:
        Cache.update = previous

    return uninstall


def _after_append(keys, values, layer_idx, spec, start, end, rope):
    for step in spec.pipeline:
        callback = AFTER_APPEND.get(step.method)
        if callback is None:
            continue
        for target, tensor, selection in (("k", keys, step.k_layers), ("v", values, step.v_layers)):
            if _enabled(selection, layer_idx) and tensor.shape[-2] >= end:
                callback(tensor, target=target, layer_idx=layer_idx, start=start,
                         end=end, rope_tables=rope, **step.kwargs)


def _dense_prompt(spec: KvSpec, start: int, key_states) -> bool:
    """The prompt (first multi-token update) attends to uncompressed K/V when the spec asks for it."""
    return spec.prompt_attention == "dense" and start == 0 and key_states.shape[-2] > 1


def _enabled(selection: LayerSelection, layer_idx: int) -> bool:
    if selection == "all":
        return True
    return layer_idx in selection


def _seq_length(cache, layer_idx: int) -> int:
    getter = getattr(cache, "get_seq_length", None)
    if getter is None:
        return 0
    try:
        return int(getter(layer_idx))
    except TypeError:
        return int(getter())
