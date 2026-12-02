import json
import os
import unittest

from ergocheck import cost, fit

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def config(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as fh:
        return json.load(fh)


class KvCache(unittest.TestCase):
    def setUp(self):
        self.cfg = config("config-ergo-shape.json")

    def test_layer_split(self):
        self.assertEqual(fit.layer_split(self.cfg), (16, 48))
        self.assertEqual(fit.layer_split(config("config-dense.json")), (32, 0))

    def test_per_token(self):
        # 16 global layers x 8 KV heads x 128 x 2 (K and V) x 2 bytes = 64 KiB in BF16, half that in FP8
        self.assertEqual(fit.kv_per_token(self.cfg, "bf16"), 64 * 1024)
        self.assertEqual(fit.kv_per_token(self.cfg, "fp8"), 32 * 1024)

    def test_sliding_window_part_is_fixed(self):
        # 48 local layers x 512 tokens x 8 x 128 x 2 x 2 bytes = 96 MiB per sequence in BF16
        self.assertEqual(fit.kv_local_per_sequence(self.cfg, "bf16"), 96 * 2 ** 20)
        self.assertEqual(fit.kv_for(self.cfg, 100, 1, "bf16"), 100 * 64 * 1024 + 48 * 100 * 8 * 128 * 2 * 2)
        self.assertEqual(fit.kv_for(self.cfg, 1_048_576, 1, "bf16"), 64 * 2 ** 30 + 96 * 2 ** 20)

    def test_head_dim_fallback(self):
        self.assertEqual(fit.head_dim(config("config-dense.json")), 128)
        self.assertEqual(fit.kv_per_token(config("config-dense.json"), "bf16"), 32 * 8 * 128 * 2 * 2)


class Plan(unittest.TestCase):
    def setUp(self):
        self.cfg = config("config-ergo-shape.json")
        self.weights = fit.MEASURED["mxfp4"][1]

    def test_eight_gpus_of_141_gb(self):
        p = fit.plan(self.cfg, self.weights, 131072, 1, "fp8", gpu_mem_gb=141, gpus=8)
        self.assertTrue(p["fits"])
        self.assertEqual(p["min_gpus"], 5)
        self.assertEqual(p["min_gpus_power_of_two"], 8)
        usable = 141e9 * 0.9 * 8
        self.assertEqual(p["max_kv_tokens"], int((usable - self.weights - 48 * 1024 * 1024) // (32 * 1024)))

    def test_does_not_fit(self):
        p = fit.plan(self.cfg, self.weights, 131072, 1, "fp8", gpu_mem_gb=32, gpus=2)
        self.assertFalse(p["fits"])
        self.assertEqual(p["min_gpus"], 22)

    def test_without_gpus(self):
        p = fit.plan(self.cfg, self.weights, 4096)
        self.assertNotIn("min_gpus", p)
        self.assertIn("Total before activations and overhead", fit.render(p))

    def test_render(self):
        text = fit.render(fit.plan(self.cfg, self.weights, 1_048_576, 1, "bf16", gpu_mem_gb=141, gpus=8))
        self.assertIn("Weights: 626.1 GB (583.1 GiB)", text)
        self.assertIn("KV cache per token of context (bf16): 64.0 KiB + 96.0 MiB fixed per sequence", text)
        self.assertIn("8 GPUs: fits", text)

    def test_measured_sizes(self):
        self.assertEqual({k: round(v[1] / 1e9, 1) for k, v in fit.MEASURED.items()},
                         {"mxfp4": 626.1, "mxfp8": 1167.3, "bf16": 2215.8})


class HuggingFace(unittest.TestCase):
    def test_weight_bytes_follow_pagination(self):
        pages = {
            "https://huggingface.co/api/models/o/r/tree/main?recursive=true": (
                [{"type": "file", "path": "model-00001.safetensors", "size": 10, "lfs": {"size": 1000}},
                 {"type": "file", "path": "config.json", "size": 5},
                 {"type": "directory", "path": "assets", "size": 0}],
                {"Link": '<https://huggingface.co/api/models/o/r/tree/main?recursive=true&cursor=X>; rel="next"'}),
            "https://huggingface.co/api/models/o/r/tree/main?recursive=true&cursor=X": (
                [{"type": "file", "path": "sub/model-00002.safetensors", "size": 2000}], {}),
        }
        self.assertEqual(fit.hf_weight_bytes("o/r", get_json=lambda url: pages[url]), 3000)

    def test_config_url(self):
        seen = []
        fit.hf_config("o/r", get_json=lambda url: (seen.append(url) or ({"num_hidden_layers": 1}, {})))
        self.assertEqual(seen, ["https://huggingface.co/o/r/resolve/main/config.json"])


class Cost(unittest.TestCase):
    def test_global_and_us(self):
        self.assertAlmostEqual(cost.cost(1_000_000, 1_000_000, profile="global")["total"], 4.00)
        self.assertAlmostEqual(cost.cost(1_000_000, 1_000_000, profile="us")["total"], 4.40)

    def test_cache(self):
        parts = cost.cost(0, 0, cache_read=1_000_000, cache_write=1_000_000)
        self.assertAlmostEqual(parts["cache_read"], 0.03)
        self.assertAlmostEqual(parts["cache_write"], 1.25)

    def test_profile_of(self):
        self.assertEqual(cost.profile_of("global.amazon.ergo-1.0"), "global")
        self.assertEqual(cost.profile_of("us.amazon.ergo-1.0"), "us")
        with self.assertRaises(ValueError):
            cost.profile_of("amazon.ergo-1.0")

    def test_render_rupees(self):
        text = cost.render(cost.cost(2000, 6000), "global", inr=90, gst=18)
        self.assertIn("total        $0.020000", text)
        self.assertIn("at Rs 90 per US$: Rs 1.8000", text)
        self.assertIn("with 18% GST: Rs 2.1240", text)


if __name__ == "__main__":
    unittest.main()
