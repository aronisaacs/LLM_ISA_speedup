"""The sink + window (kv.dense_keys, engine/kv_compress/window.py): spec, the per-pair rule, and a tiny Llama."""

import unittest
from types import SimpleNamespace

import torch

from catalog.compressions import vector_compress
from engine.kv_compress.install import install
from engine.kv_compress.spec import parse_kv_spec
from engine.kv_compress.window import window_attention

DENSE_KEYS = {"sink": 4, "window": 32}


def windowed(kv, sink, window):
    return {**kv, "dense_keys": {"sink": sink, "window": window}}


class SpecTests(unittest.TestCase):
    def test_written_only_when_set_and_round_trips(self):
        kv = vector_compress(prune_pct=50)
        self.assertNotIn("dense_keys", parse_kv_spec(kv).to_dict())
        self.assertEqual(parse_kv_spec(windowed(kv, 4, 32)).to_dict()["dense_keys"], DENSE_KEYS)

    def test_rejected_where_it_does_not_apply(self):
        kv = vector_compress(prune_pct=50)
        for bad in ({"sink": 4}, {"sink": -1, "window": 32}, {"sink": 4, "window": True}, [4, 32]):
            with self.assertRaises(ValueError):
                parse_kv_spec({**kv, "dense_keys": bad})
        with self.assertRaises(ValueError):  # a method that does not compress each vector on its own
            parse_kv_spec(windowed({"pipeline": [{"method": "spatial", "saving": 0.25}]}, 4, 32))
        with self.assertRaises(ValueError):
            parse_kv_spec({**windowed(kv, 4, 32), "prompt_attention": "dense"})
        with self.assertRaises(ValueError):  # the old cache-side window is gone
            parse_kv_spec({"pipeline": [{**kv["pipeline"][0], "recent_window": 32}]})


class PairRuleTests(unittest.TestCase):
    def test_each_pair_is_dense_in_the_sink_or_the_querys_window(self):
        torch.manual_seed(0)
        module = SimpleNamespace(num_key_value_groups=2, scaling=0.25)
        keys, queries, sink, window = 12, 5, 2, 3
        q = torch.randn(1, 4, queries, 8, dtype=torch.float64)
        kd, vd, kc, vc = (torch.randn(1, 2, keys, 8, dtype=torch.float64) for _ in range(4))
        out = window_attention(module, q, kd, vd, kc, vc, sink, window)
        self.assertEqual(out.shape, (1, queries, 4, 8))
        for head in range(4):
            kv_head = head // 2
            for i in range(queries):
                pos = keys - queries + i
                dense = [j < sink or pos - j < window for j in range(pos + 1)]
                k = torch.stack([(kd if d else kc)[0, kv_head, j] for j, d in enumerate(dense)])
                v = torch.stack([(vd if d else vc)[0, kv_head, j] for j, d in enumerate(dense)])
                p = torch.softmax(q[0, head, i] @ k.T * 0.25, dim=-1)
                torch.testing.assert_close(out[0, i, head], p @ v)

    def test_pair_count_matches_the_mask(self):
        from engine.kv_compress.window import dense_pairs, sequence_pairs

        for length, sink, window in ((12, 2, 3), (40, 4, 32), (7, 0, 0), (9, 20, 1), (1, 4, 32)):
            pos = torch.arange(length)
            causal = pos.view(1, -1) <= pos.view(-1, 1)
            dense = causal & dense_pairs(pos.view(-1, 1), pos.view(1, -1), sink, window)
            self.assertEqual(sequence_pairs(length, sink, window), (int(dense.sum()), int(causal.sum())))

    def test_dense_share_pools_prompts_and_answers_over_the_samples(self):
        from engine.kv_compress.window import dense_share, sequence_pairs

        lm = SimpleNamespace(tok_encode=lambda text, add_special_tokens=None: list(text))  # one token per character
        samples = {"gsm8k": [{"arguments": [("x" * 30, {"until": ["Q:"]})], "resps": [["y" * 20]]}],
                   "ceval": [{"arguments": [("c" * 50, " A"), ("c" * 50, " B")], "resps": [[(-1.0, False)]] * 2}]}
        got = dense_share(samples, lm, 4, 32)
        parts = [sequence_pairs(50, 4, 32), sequence_pairs(52, 4, 32), sequence_pairs(52, 4, 32)]
        self.assertEqual((got["dense"], got["total"]), tuple(map(sum, zip(*parts))))
        self.assertAlmostEqual(got["share"], got["dense"] / got["total"])

    def test_a_padded_batch_equals_each_row_alone(self):
        torch.manual_seed(1)
        module = SimpleNamespace(num_key_value_groups=2, scaling=0.3)
        keys, queries, sink, window = 14, 6, 2, 3
        pads = [0, 3, 5]
        q = torch.randn(3, 4, queries, 8, dtype=torch.float64)
        kd, vd, kc, vc = (torch.randn(3, 2, keys, 8, dtype=torch.float64) for _ in range(4))
        pos = torch.arange(keys)
        mask = (pos.view(1, 1, 1, -1) >= torch.tensor(pads).view(-1, 1, 1, 1)).expand(3, 1, queries, keys)
        out = window_attention(module, q, kd, vd, kc, vc, sink, window, mask, pads)
        for row, pad in enumerate(pads):
            alone = window_attention(module, q[row:row + 1], *(t[row:row + 1, :, pad:] for t in (kd, vd, kc, vc)),
                                     sink, window)
            real = max(0, queries - (keys - pad))  # the row's queries that are padding produce unused output
            torch.testing.assert_close(out[row, real:], alone[0, real:])
            self.assertTrue(bool(torch.isfinite(out[row]).all()))

    def test_a_batch_without_padding_is_refused(self):
        module = SimpleNamespace(num_key_value_groups=1, scaling=1.0)
        x = torch.randn(2, 1, 3, 4)
        with self.assertRaises(ValueError):
            window_attention(module, x, x, x, x, x, 1, 1)


def tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    return LlamaForCausalLM(config).eval().to(torch.float64)


def logits(model, kv, ids, steps=3):
    """Prompt, then ``steps`` decode tokens through the cache: every position's logits."""
    uninstall = install(SimpleNamespace(model=model), parse_kv_spec(kv)) if kv else (lambda: None)
    try:
        with torch.inference_mode():
            out = model(input_ids=ids, use_cache=True)
            rows, cache = [out.logits[0]], out.past_key_values
            for t in range(steps):
                out = model(input_ids=torch.tensor([[t + 1]]), past_key_values=cache, use_cache=True)
                rows.append(out.logits[0])
                cache = out.past_key_values
    finally:
        uninstall()
    return torch.cat(rows), cache


class TinyLlamaTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_llama()
        self.ids = (torch.arange(10) * 7 % 64).unsqueeze(0)
        self.kv = vector_compress(k_layers="all", v_layers=[1], prune_pct=50)

    def test_window_zero_equals_every_token_compressed(self):
        plain, _ = logits(self.model, self.kv, self.ids)
        none_dense, cache = logits(self.model, windowed(self.kv, 0, 0), self.ids)
        torch.testing.assert_close(none_dense, plain)
        self.assertFalse(bool((cache.layers[1].values == 0).any()))  # the cache itself stays dense

    def test_a_window_over_every_key_equals_dense(self):
        dense, _ = logits(self.model, None, self.ids)
        all_dense, _ = logits(self.model, windowed(self.kv, 0, 64), self.ids)
        torch.testing.assert_close(all_dense, dense)
        sink_only, _ = logits(self.model, windowed(self.kv, 64, 0), self.ids)
        torch.testing.assert_close(sink_only, dense)

    def test_sink_and_window_differ_from_both(self):
        dense, _ = logits(self.model, None, self.ids)
        plain, _ = logits(self.model, self.kv, self.ids)
        mixed, _ = logits(self.model, windowed(self.kv, 2, 3), self.ids)
        self.assertFalse(torch.allclose(mixed, dense))
        self.assertFalse(torch.allclose(mixed, plain))
        torch.testing.assert_close(mixed[:3], dense[:3])  # the first 3 prompt tokens see only sink/window keys

    def test_batched_generation_equals_one_prompt_at_a_time(self):
        prompts = [[5, 9, 3, 7, 1, 8, 2, 6, 4], [11, 4, 9], [3, 3, 8, 1, 12, 7]]
        kv = windowed(self.kv, 2, 3)
        self.model.generation_config.pad_token_id = 0

        def generate(rows):
            width = max(map(len, rows))
            ids = torch.tensor([[0] * (width - len(r)) + r for r in rows])
            mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows])
            uninstall = install(SimpleNamespace(model=self.model), parse_kv_spec(kv))
            try:
                with torch.inference_mode():
                    out = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=8, do_sample=False,
                                              use_cache=True)
            finally:
                uninstall()
            return out[:, width:].tolist()

        batched = generate(prompts)
        alone = [generate([p])[0] for p in prompts]
        self.assertEqual(batched, alone)

    def test_uninstall_restores_the_attention_function(self):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        name = self.model.config._attn_implementation
        before = ALL_ATTENTION_FUNCTIONS[name] if name in ALL_ATTENTION_FUNCTIONS else None
        logits(self.model, windowed(self.kv, 4, 32), self.ids)
        after = ALL_ATTENTION_FUNCTIONS[name] if name in ALL_ATTENTION_FUNCTIONS else None
        self.assertIs(after, before)
        self.assertNotIn(name, ALL_ATTENTION_FUNCTIONS._local_mapping)


if __name__ == "__main__":
    unittest.main()


class RecordTests(unittest.TestCase):
    """The sweep records each run through multi_run._record: the dense share must reach the index row."""

    def test_multi_run_records_the_dense_share(self):
        import tempfile
        from pathlib import Path

        from engine.eval_runner.cache import simulation_identity
        from engine.eval_runner.index import find_result
        from engine.multi_run import _record

        kv = windowed(vector_compress(prune_pct=50), 4, 32)
        base = {"model_args": "pretrained=test/window-model", "tasks": ["gsm8k"], "num_fewshot": 0}
        identity = simulation_identity(base, {}, parse_kv_spec(kv))
        results = {"results": {"gsm8k": {"exact_match,none": 0.5}},
                   "dense_pairs": {"sink": 4, "window": 32, "dense": 30, "total": 120, "share": 0.25}}
        with tempfile.TemporaryDirectory() as tmp:
            _record(results, identity, Path(tmp))
            self.assertEqual(find_result(identity, Path(tmp))["dense_share"], 0.25)
