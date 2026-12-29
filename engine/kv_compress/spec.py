"""Parse and validate the JSON ``kv`` object on a configuration.

Turns {pipeline: [{method, k_layers, v_layers, ...}]} into KvSpec / PipelineStep.
Unknown methods or keys fail here so a typo cannot silently run dense.
``prompt_attention: "dense"`` stores the prompt compressed but lets the prompt's own
attention use its uncompressed K/V (decode still reads the compressed cache).
``dense_keys: {"sink": S, "window": W}``: the cache stays dense and attention reads each key dense when it is one
of the first S tokens or one of the query's W newest keys, compressed otherwise (window.py; per-vector methods only).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping

from engine.kv_compress.methods import METHODS, PER_VECTOR, validate_options

LayerSelection = Literal["all"] | frozenset[int]

_ALLOWED_KV_KEYS = {"pipeline", "prompt_attention", "dense_keys"}
PROMPT_ATTENTION = ("compressed", "dense")
_STEP_RESERVED_KEYS = {"method", "k_layers", "v_layers"}


@dataclass(frozen=True)
class PipelineStep:
    method: str
    k_layers: LayerSelection
    v_layers: LayerSelection
    kwargs: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "method": self.method,
            "k_layers": _layers_to_json(self.k_layers),
            "v_layers": _layers_to_json(self.v_layers),
        }
        payload.update(self.kwargs)
        return payload


@dataclass(frozen=True)
class KvSpec:
    pipeline: tuple[PipelineStep, ...] = ()
    prompt_attention: str = "compressed"
    dense_keys: Mapping[str, int] | None = None  # {"sink": S, "window": W}, window.py

    def is_identity(self) -> bool:
        return len(self.pipeline) == 0

    def to_dict(self) -> dict[str, Any]:
        """Defaults (compressed prompt attention, no dense keys) are not written, so earlier runs keep their identity."""
        payload: dict[str, Any] = {"pipeline": [step.to_dict() for step in self.pipeline]}
        if self.prompt_attention != "compressed":
            payload["prompt_attention"] = self.prompt_attention
        if self.dense_keys is not None:
            payload["dense_keys"] = dict(self.dense_keys)
        return payload


def parse_kv_spec(value: Any | None) -> KvSpec:
    """Parse a JSON ``kv`` object. ``None`` or ``{}`` means dense (identity)."""
    if value is None:
        return KvSpec()
    if not isinstance(value, dict):
        raise TypeError("kv must be a mapping or omitted")
    unknown = set(value) - _ALLOWED_KV_KEYS
    if unknown:
        raise ValueError(f"kv contains unknown keys: {sorted(unknown, key=str)!r}")
    pipeline_value = value.get("pipeline", [])
    if pipeline_value is None:
        pipeline_value = []
    if not isinstance(pipeline_value, list):
        raise TypeError("kv.pipeline must be a list")
    prompt_attention = value.get("prompt_attention", "compressed")
    if prompt_attention not in PROMPT_ATTENTION:
        raise ValueError(f"kv.prompt_attention must be one of {PROMPT_ATTENTION}, got {prompt_attention!r}")
    pipeline = tuple(_parse_step(step, index) for index, step in enumerate(pipeline_value))
    dense_keys = _parse_dense_keys(value.get("dense_keys"), pipeline, prompt_attention)
    return KvSpec(pipeline=pipeline, prompt_attention=prompt_attention, dense_keys=dense_keys)


def _parse_dense_keys(value: Any, pipeline: tuple[PipelineStep, ...], prompt_attention: str):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"sink", "window"}:
        raise ValueError('kv.dense_keys must be {"sink": S, "window": W}')
    for name in ("sink", "window"):
        number = value[name]
        if isinstance(number, bool) or not isinstance(number, int) or number < 0:
            raise ValueError(f"kv.dense_keys.{name} must be a non-negative integer")
    if prompt_attention != "compressed":
        raise ValueError("kv.dense_keys and kv.prompt_attention cannot be combined")
    others = sorted({step.method for step in pipeline} - PER_VECTOR)
    if others:
        raise ValueError(f"kv.dense_keys needs methods that compress each vector on its own, not {others}")
    return {"sink": value["sink"], "window": value["window"]}


def _parse_step(step: Any, index: int) -> PipelineStep:
    if not isinstance(step, dict):
        raise TypeError(f"kv.pipeline[{index}] must be a mapping")
    method = step.get("method")
    if not isinstance(method, str) or not method.strip():
        raise ValueError(f"kv.pipeline[{index}].method must be a non-empty string")
    if method not in METHODS:
        known = ", ".join(sorted(METHODS)) or "(none registered)"
        raise ValueError(
            f"kv.pipeline[{index}] uses unknown method {method!r}. Known methods: {known}"
        )
    kwargs = {key: copy_value for key, copy_value in step.items() if key not in _STEP_RESERVED_KEYS}
    validate_options(method, kwargs)
    return PipelineStep(
        method=method,
        k_layers=_parse_layers(step.get("k_layers"), f"kv.pipeline[{index}].k_layers"),
        v_layers=_parse_layers(step.get("v_layers"), f"kv.pipeline[{index}].v_layers"),
        kwargs=dict(kwargs),
    )


def _parse_layers(value: Any, label: str) -> LayerSelection:
    if value is None:
        return frozenset()
    if value == "all":
        return "all"
    if isinstance(value, bool) or not isinstance(value, list):
        raise TypeError(f"{label} must be 'all', a list of layer indices, or omitted")
    layers: set[int] = set()
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise TypeError(f"{label} entries must be integers")
        if item < 0:
            raise ValueError(f"{label} entries must be non-negative")
        layers.add(item)
    return frozenset(layers)


def _layers_to_json(layers: LayerSelection) -> str | list[int]:
    if layers == "all":
        return "all"
    return sorted(layers)
