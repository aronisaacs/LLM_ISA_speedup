"""Apply methods' query transforms (``QUERY_TRANSFORMS``) to the post-RoPE query of every attention layer.

The model's ``apply_rotary_pos_emb`` is wrapped, as in ``importance.capture_queries``, so the transform sees the
query exactly as attention uses it. It applies to every layer that calls the rotary (all of Llama's and CodeLlama's,
Qwen3.5's full-attention layers), so a step with a query transform must compress K in every layer.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable

from engine.kv_compress.importance import MODULES
from engine.kv_compress.methods import QUERY_TRANSFORMS
from engine.kv_compress.spec import KvSpec


def transforms(spec: KvSpec) -> list[Callable]:
    """The query transforms the spec's options turn on, in pipeline order."""
    found = []
    for step in spec.pipeline:
        factory = QUERY_TRANSFORMS.get(step.method)
        transform = None if factory is None else factory(**step.kwargs)
        if transform is None:
            continue
        if step.k_layers != "all":
            raise ValueError(f"{step.method}: a query transform applies to every layer, so k_layers must be 'all'")
        found.append(transform)
    return found


def install(model_type: str, active: list[Callable]) -> Callable[[], None]:
    key = "qwen3_5" if model_type.startswith("qwen3_5") else model_type
    if key not in MODULES:
        raise ValueError(f"query transforms support {', '.join(MODULES)} only, got {model_type!r}")
    module = importlib.import_module(MODULES[key])
    original = module.apply_rotary_pos_emb

    def rotary(*args, **kwargs):
        query, key_states = original(*args, **kwargs)
        for transform in active:
            query = transform(query)
        return query, key_states

    module.apply_rotary_pos_emb = rotary

    def uninstall() -> None:
        module.apply_rotary_pos_emb = original

    return uninstall
