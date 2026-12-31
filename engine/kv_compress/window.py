"""Sink + sliding window: the first tokens and each query's newest keys are read uncompressed.

``kv.dense_keys = {"sink": S, "window": W}``: the cache stays dense, and attention reads each (query, key) pair
dense when the key is one of the first S tokens or one of the query's W newest keys (the query's own included),
compressed everywhere else. Every query has its own window, the prompt's too. This is checksparse_sparsify's sink + window
(StreamingLLM's, Xiao et al., ICLR 2024), as in its ``kvcompress/window.py``: ``dense_pairs`` and
``window_attention`` are that code.

How it is wired: ``Cache.update`` stores the new K/V as they are and marks the layer (``cache.py``); the attention
function transformers looks up for the model (``ALL_ATTENTION_FUNCTIONS``) is wrapped, and for a marked layer it
compresses that layer's whole cache with the pipeline and attends with both copies. As in checksparse_sparsify,
compression applies only when there is a KV cache. A batch above one (our extension) needs left padding with an
attention mask, as lm-eval's generation has (``padding.py``); its log-likelihood calls run at batch size 1.
"""

from __future__ import annotations

import sys
from collections.abc import Callable

import torch
from torch import nn

from engine.kv_compress import padding
from engine.kv_compress.pipeline import compress_kv
from engine.kv_compress.spec import KvSpec

# Above this many (query, key) pairs, the queries are processed in chunks so long prompts fit in memory. Every
# row's softmax is unchanged by the chunking.
CHUNK_PAIRS = 1 << 24

# Layers whose cache was updated since their last attention call (set by cache.py, read here).
PENDING: set[int] = set()


def repeat_kv(x: torch.Tensor, groups: int) -> torch.Tensor:
    """[batch, kv_heads, tokens, d] -> [batch, kv_heads * groups, tokens, d], each KV head repeated for its queries."""
    if groups == 1:
        return x
    batch, kv_heads, tokens, d = x.shape
    return x[:, :, None].expand(batch, kv_heads, groups, tokens, d).reshape(batch, kv_heads * groups, tokens, d)


def dense_pairs(query_pos: torch.Tensor, key_pos: torch.Tensor, sink: int, window: int) -> torch.Tensor:
    """True where the key is in the sink or within the query's window."""
    return (key_pos < sink) | ((query_pos - key_pos) < window)


def window_attention(module, query, key_dense, value_dense, key_compressed, value_compressed, sink, window,
                     attention_mask=None, pads=None):
    """Causal attention; the queries are the last positions of the cache. Returns [batch, queries, heads, d].

    Batch size 1 is checksparse_sparsify's code. A batch (our extension) needs the model's ``attention_mask`` and each row's left
    padding ``pads``: the window depends only on query - key, which padding leaves unchanged; the sink counts from
    each row's first real token; padded keys are masked by the model's mask, as in its own attention.
    """
    batch, _, queries, _ = query.shape
    keys = key_dense.size(-2)
    if batch != 1 and pads is None:
        raise ValueError("a batch above one needs each row's left padding")
    if queries == 1 or batch * queries * keys <= CHUNK_PAIRS:
        return _block(module, query, key_dense, value_dense, key_compressed, value_compressed, sink, window,
                      _allowed(attention_mask, queries, keys), pads)

    chunk = max(64, CHUNK_PAIRS // (batch * keys))
    allowed = _allowed(attention_mask, queries, keys)
    outputs = []
    for start in range(0, queries, chunk):
        end = min(queries, start + chunk)
        last_key = keys - queries + end  # later keys are masked for every query of this chunk
        part = None if allowed is None else allowed[:, :, start:end, :last_key]
        outputs.append(_block(module, query[:, :, start:end],
                              key_dense[:, :, :last_key], value_dense[:, :, :last_key],
                              key_compressed[:, :, :last_key], value_compressed[:, :, :last_key], sink, window,
                              part, pads))
    return torch.cat(outputs, dim=1)


def _allowed(attention_mask, queries, keys):
    """The model's 4-D mask as booleans (True: may attend), or None (causal only, no padding)."""
    if attention_mask is None:
        return None
    mask = attention_mask[..., -queries:, :keys]
    return mask if mask.dtype == torch.bool else mask == 0


def _block(module, query, key_dense, value_dense, key_compressed, value_compressed, sink, window, allowed=None,
           pads=None):
    queries, keys = query.size(-2), key_dense.size(-2)
    query_pos = torch.arange(keys - queries, keys, device=query.device).view(queries, 1)
    key_pos = torch.arange(keys, device=query.device).view(1, keys)
    causal = key_pos <= query_pos
    if pads is None:
        dense = dense_pairs(query_pos, key_pos, sink, window)
    else:  # [batch, 1, queries, keys]: the sink at each row's first real token
        first = torch.as_tensor(pads, device=query.device).view(-1, 1, 1, 1)
        dense = (((key_pos - first) < sink) | ((query_pos - key_pos) < window)) & (key_pos >= first)
    keep = causal if allowed is None else causal & allowed
    groups = module.num_key_value_groups

    score_dense = torch.matmul(query, repeat_kv(key_dense, groups).transpose(2, 3)) * module.scaling
    score_compressed = torch.matmul(query, repeat_kv(key_compressed, groups).transpose(2, 3)) * module.scaling
    scores = torch.where(dense, score_dense, score_compressed).to(torch.float32).masked_fill(~keep, float("-inf"))
    del score_dense, score_compressed
    probs = nn.functional.softmax(scores, dim=-1)
    del scores
    if allowed is not None:  # a padded query sees no key: its output is unused, keep it finite
        probs = torch.nan_to_num(probs, nan=0.0)

    out = torch.matmul((probs * dense).to(query.dtype), repeat_kv(value_dense, groups))
    out = out + torch.matmul((probs * ~dense).to(query.dtype), repeat_kv(value_compressed, groups))
    return out.transpose(1, 2).contiguous()


def sequence_pairs(length: int, sink: int, window: int) -> tuple[int, int]:
    """(pairs read dense, all causal pairs) of one sequence of ``length`` tokens, every token a query."""
    dense = total = 0
    for pos in range(length):
        seen = pos + 1
        in_window = min(seen, window)
        dense += in_window + max(0, min(sink, seen - in_window))
        total += seen
    return dense, total


def dense_share(samples: dict, lm, sink: int, window: int) -> dict | None:
    """checksparse_sparsify's dense share, on this run's sequences: the part of all causal (query, key) pairs that the sink +
    window reads dense, pooled over every sequence. A sequence is a request's prompt and its answer (generation) or
    continuation (log-likelihood), as lm-eval logs them (``samples`` of ``simple_evaluate``), tokenized as lm-eval
    does. Counted from the samples, not in the attention, so it does not depend on the batch: a batch keeps
    generating for rows already past their stop sequence."""
    dense = total = 0
    for rows in samples.values():
        for row in rows:
            for args, resps in zip(row["arguments"], row["resps"]):
                context, second = args[0], args[1]
                if isinstance(second, str):  # log-likelihood: the model reads context + continuation
                    length = len(lm.tok_encode(context)) + len(lm.tok_encode(second, add_special_tokens=False))
                else:  # generation: the prompt, then the answer
                    answer = resps[0] if resps else ""
                    length = len(lm.tok_encode(context)) + len(lm.tok_encode(answer, add_special_tokens=False))
                d, t = sequence_pairs(length, sink, window)
                dense, total = dense + d, total + t
    if not total:
        return None
    return {"sink": sink, "window": window, "dense": dense, "total": total, "share": dense / total}


def patch_attention(spec: KvSpec, attn_implementation: str, rope=None) -> Callable[[], None]:
    """Wrap the model's attention function so marked layers attend through the sink + window.

    Returns a zero-arg uninstall function.
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    name = attn_implementation or "eager"
    local = ALL_ATTENTION_FUNCTIONS._local_mapping
    had_local, previous = name in local, local.get(name)
    original = ALL_ATTENTION_FUNCTIONS[name] if name in ALL_ATTENTION_FUNCTIONS else None
    sink, window = spec.dense_keys["sink"], spec.dense_keys["window"]

    def attention(module, query, key, value, attention_mask, *args, **kwargs):
        layer = getattr(module, "layer_idx", None)
        if layer not in PENDING:  # no cache update (no KV cache, or not a decoder attention layer)
            return _fallback(original, module)(module, query, key, value, attention_mask, *args, **kwargs)
        PENDING.discard(layer)
        key_compressed, value_compressed = compress_kv(key, value, layer, spec, seq_start=0, rope=rope)
        if key_compressed is key and value_compressed is value:  # nothing compressed in this layer
            return _fallback(original, module)(module, query, key, value, attention_mask, *args, **kwargs)
        batch = query.size(0)
        pads = None if batch == 1 else padding.left_pads(batch, key.size(-2))
        out = window_attention(module, query, key, value, key_compressed, value_compressed, sink, window,
                               attention_mask, pads)
        return out, None

    ALL_ATTENTION_FUNCTIONS[name] = attention

    def uninstall() -> None:
        PENDING.clear()
        if had_local:
            local[name] = previous
        else:
            local.pop(name, None)

    return uninstall


def _fallback(original, module):
    """The function the model would have used: the registered one, or its own eager attention."""
    if original is not None:
        return original
    return sys.modules[type(module).__module__].eager_attention_forward
