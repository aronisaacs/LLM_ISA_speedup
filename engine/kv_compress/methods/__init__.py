"""Name → apply() table used by the pipeline.

Each algorithm under compression_topics registers itself on METHODS when this
module is imported. get_method looks up a JSON "method" name.
"""

from collections.abc import Callable

import torch

Method = Callable[..., torch.Tensor]

METHODS: dict[str, Method] = {}
# Optional method-owned callbacks for groups completed across cache updates.
AFTER_APPEND: dict[str, Callable] = {}
OPTION_SIGNATURES: dict[str, Callable] = {}
# Optional declarative checks before model loading; algorithm-owned.
OPTION_VALIDATORS: dict[str, Callable] = {}
# Methods that compress each vector on its own, so the sink + window (``kv.dense_keys``, window.py) can recompress
# the whole cache at every attention call and read any (query, key) pair dense or compressed.
PER_VECTOR: set[str] = set()
# Methods that group consecutive tokens and so need each row's left padding (engine/kv_compress/padding.py).
NEEDS_PADDING: set[str] = set()
# Optional: method -> f(**step options) -> a function query -> query, or None when the options leave the query
# as it is; applied to the post-RoPE query of every attention layer (engine/kv_compress/query.py).
QUERY_TRANSFORMS: dict[str, Callable] = {}


def validate_options(name, options):
    """Reject misspelled method options, even for kernels accepting **context."""
    import inspect
    parameters = inspect.signature(OPTION_SIGNATURES.get(name, get_method(name))).parameters
    allowed = {key for key, value in parameters.items()
               if value.kind not in (value.VAR_KEYWORD, value.VAR_POSITIONAL)}
    allowed -= {"tensor", "layer_idx", "target", "seq_start", "rope_tables"}
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"{name} contains unknown options: {sorted(unknown)}")
    validator = OPTION_VALIDATORS.get(name)
    if validator is not None:
        validator(options)



def get_method(name: str) -> Method:
    try:
        return METHODS[name]
    except KeyError as error:
        known = ", ".join(sorted(METHODS)) or "(none registered)"
        raise ValueError(f"Unknown KV compress method {name!r}. Known methods: {known}") from error


import compression_topics as _compression_topics  # noqa: E402,F401
