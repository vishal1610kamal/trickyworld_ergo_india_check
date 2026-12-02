import io
import json
import unittest
import urllib.error

from ergocheck import ask, profiles


def clock(*ticks):
    it = iter(ticks)
    return lambda: next(it)


class FakeRuntime:
    """Stands in for a boto3 bedrock-runtime client; replays ConverseStream events."""

    def __init__(self, events):
        self.events, self.kwargs = events, None

    def converse_stream(self, **kwargs):
        self.kwargs = kwargs
        return {"stream": iter(self.events), "ResponseMetadata": {"RequestId": "req-should-not-print"}}


STREAM = [
    {"messageStart": {"role": "assistant"}},
    {"contentBlockDelta": {"delta": {"reasoningContent": {"text": "Think about slicing."}}, "contentBlockIndex": 0}},
    {"contentBlockDelta": {"delta": {"reasoningContent": {"text": " Done."}}, "contentBlockIndex": 0}},
    {"contentBlockStop": {"contentBlockIndex": 0}},
    {"contentBlockDelta": {"delta": {"text": "def rev(s):"}, "contentBlockIndex": 1}},
    {"contentBlockDelta": {"delta": {"text": "\n    return s[::-1]"}, "contentBlockIndex": 1}},
    {"messageStop": {"stopReason": "end_turn"}},
    {"metadata": {"usage": {"inputTokens": 40, "outputTokens": 360, "totalTokens": 400},
                  "metrics": {"latencyMs": 5100}}},
]


class Converse(unittest.TestCase):
    def test_timings_tokens_cost(self):
        client = FakeRuntime(STREAM)
        # t0, two reasoning deltas, two text deltas, end
        res = ask.converse_stream(client, "Reverse a string in Python.", clock=clock(0.0, 1.5, 1.6, 3.0, 3.1, 5.0))
        self.assertEqual(client.kwargs["modelId"], "global.amazon.ergo-1.0")
        self.assertEqual(client.kwargs["inferenceConfig"], {"maxTokens": 8192})
        self.assertNotIn("additionalModelRequestFields", client.kwargs)
        self.assertEqual((res["first_token_s"], res["first_answer_s"], res["total_s"]), (1.5, 3.0, 5.0))
        self.assertEqual((res["input_tokens"], res["output_tokens"]), (40, 360))
        self.assertEqual(res["reasoning_chars"], len("Think about slicing. Done."))
        self.assertEqual(res["answer"], "def rev(s):\n    return s[::-1]")
        self.assertEqual(res["stop_reason"], "end_turn")
        self.assertEqual(res["server_latency_ms"], 5100)
        self.assertAlmostEqual(res["cost_usd"], 40 * 1e-6 + 360 * 3e-6)
        self.assertEqual(res["answer_tokens_per_s"], round(360 / 3.5, 3))
        self.assertFalse(res["empty_answer"])
        self.assertNotIn("req-should-not-print", json.dumps(res))

    def test_extra_fields_and_system(self):
        client = FakeRuntime(STREAM)
        ask.converse_stream(client, "x", model="us.amazon.ergo-1.0", max_tokens=16384, system="be brief",
                            extra={"reasoning_effort": "low"}, clock=clock(0, 1, 2, 3, 4, 5))
        self.assertEqual(client.kwargs["additionalModelRequestFields"], {"reasoning_effort": "low"})
        self.assertEqual(client.kwargs["system"], [{"text": "be brief"}])
        self.assertEqual(client.kwargs["inferenceConfig"], {"maxTokens": 16384})

    def test_limit_hit_before_answer(self):
        events = [STREAM[1], {"messageStop": {"stopReason": "max_tokens"}},
                  {"metadata": {"usage": {"inputTokens": 10, "outputTokens": 64}}}]
        res = ask.converse_stream(FakeRuntime(events), "x", max_tokens=64, clock=clock(0, 1, 2))
        self.assertTrue(res["empty_answer"])
        self.assertIsNone(res["first_answer_s"])
        self.assertIn("NO ANSWER TEXT", ask.render(res))

    def test_unknown_profile_has_no_price(self):
        res = ask.converse_stream(FakeRuntime(STREAM), "x", model="amazon.ergo-1.0", clock=clock(0, 1, 2, 3, 4, 5))
        self.assertIsNone(res["cost_usd"])

    def test_render(self):
        res = ask.converse_stream(FakeRuntime(STREAM), "x", clock=clock(0.0, 1.5, 1.6, 3.0, 3.1, 5.0))
        text = ask.render(res)
        self.assertIn("first token after 1.5 s, first answer text after 3.0 s, done after 5.0 s", text)
        self.assertIn("tokens: 40 in, 360 out", text)
        self.assertIn("cost at list price: $0.001120", text)
        self.assertIn("--- answer ---", text)
        self.assertNotIn("--- answer ---", ask.render(res, show_answer=False))


class FakeResponse:
    def __init__(self, lines):
        self.lines = [line.encode() for line in lines]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(self.lines)


def sse(obj):
    return "data: " + json.dumps(obj) + "\n"


class ChatCompletions(unittest.TestCase):
    def test_stream(self):
        seen = {}

        def opener(req, timeout):
            seen["url"], seen["headers"], seen["body"] = req.full_url, dict(req.header_items()), json.loads(req.data)
            return FakeResponse([": keep-alive\n",
                                 sse({"choices": [{"delta": {"reasoning_content": "Plan."}}]}),
                                 sse({"choices": [{"delta": {"content": "Hello"}}]}),
                                 sse({"choices": [{"delta": {"content": " there"}, "finish_reason": "stop"}]}),
                                 sse({"choices": [], "usage": {"prompt_tokens": 30, "completion_tokens": 90,
                                                              "prompt_tokens_details": {"cached_tokens": 10},
                                                              "completion_tokens_details": {"reasoning_tokens": 70}}}),
                                 "data: [DONE]\n"])

        res = ask.chat_stream("https://bedrock-runtime.ap-south-1.amazonaws.com/openai/v1/", "KEY", "hi",
                              effort="low", opener=opener, clock=clock(0.0, 0.8, 1.2, 1.4, 2.0))
        self.assertEqual(seen["url"], "https://bedrock-runtime.ap-south-1.amazonaws.com/openai/v1/chat/completions")
        self.assertEqual(seen["headers"]["Authorization"], "Bearer KEY")
        self.assertEqual(seen["body"]["reasoning_effort"], "low")
        self.assertEqual(seen["body"]["max_completion_tokens"], 8192)
        self.assertEqual(seen["body"]["stream_options"], {"include_usage": True})
        self.assertEqual(res["answer"], "Hello there")
        self.assertEqual((res["first_token_s"], res["first_answer_s"], res["total_s"]), (0.8, 1.2, 2.0))
        self.assertEqual((res["input_tokens"], res["cache_read_tokens"], res["output_tokens"]), (20, 10, 90))
        self.assertEqual(res["reasoning_tokens"], 70)
        self.assertEqual(res["stop_reason"], "stop")
        self.assertAlmostEqual(res["cost_usd"], 20 * 1e-6 + 10 * 0.03e-6 + 90 * 3e-6)

    def test_http_error_is_readable(self):
        def opener(req, timeout):
            raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {},
                                         io.BytesIO(b'{"message":"reasoning_effort none is not supported"}'))

        with self.assertRaises(RuntimeError) as cm:
            ask.chat_stream("https://example.invalid/v1", "KEY", "hi", opener=opener)
        self.assertIn("HTTP 400", str(cm.exception))
        self.assertIn("not supported", str(cm.exception))

    def test_without_usage_option(self):
        seen = {}

        def opener(req, timeout):
            seen["body"] = json.loads(req.data)
            return FakeResponse(["data: [DONE]\n"])

        res = ask.chat_stream("https://example.invalid/v1", "KEY", "hi", include_usage=False, opener=opener,
                              clock=clock(0, 1))
        self.assertNotIn("stream_options", seen["body"])
        self.assertNotIn("reasoning_effort", seen["body"])
        self.assertTrue(res["empty_answer"])


class FakeBedrock:
    def __init__(self):
        self.pages = [
            {"inferenceProfileSummaries": [{"inferenceProfileId": "in.example.desi-geo-2"},
                                           {"inferenceProfileId": "global.amazon.ergo-1.0"}], "nextToken": "n"},
            {"inferenceProfileSummaries": [{"inferenceProfileId": "in.example.other-7"}]},
        ]
        self.list_calls = []

    def get_inference_profile(self, inferenceProfileIdentifier):
        models = {
            "global.amazon.ergo-1.0": ["arn:aws:bedrock:ap-south-1::foundation-model/amazon.ergo-1.0",
                                       "arn:aws:bedrock:::foundation-model/amazon.ergo-1.0"],
            "in.example.desi-geo-2": ["arn:aws:bedrock:ap-south-1::foundation-model/example.desi-geo-2",
                                      "arn:aws:bedrock:ap-south-2::foundation-model/example.desi-geo-2"],
            "apac.example.pan-asia-3": ["arn:aws:bedrock:ap-south-1::foundation-model/example.pan-asia-3",
                                        "arn:aws:bedrock:ap-northeast-1::foundation-model/example.pan-asia-3"],
        }[inferenceProfileIdentifier]
        return {"inferenceProfileId": inferenceProfileIdentifier, "inferenceProfileName": "x", "type": "SYSTEM_DEFINED",
                "status": "ACTIVE", "models": [{"modelArn": a} for a in models]}

    def list_inference_profiles(self, **kw):
        self.list_calls.append(kw)
        return self.pages[1] if kw.get("nextToken") else self.pages[0]


class Profiles(unittest.TestCase):
    def test_global_profile_can_run_anywhere(self):
        d = profiles.describe(FakeBedrock(), "global.amazon.ergo-1.0")
        self.assertEqual(d["regions"], ["ap-south-1", ""])
        self.assertTrue(d["any_region"])
        self.assertFalse(d["india_only"])
        self.assertEqual(profiles.render(d), "global.amazon.ergo-1.0 (SYSTEM_DEFINED, ACTIVE): ap-south-1 (Mumbai), "
                                             "any commercial Region -> can run in any supported commercial Region")

    def test_india_and_apac(self):
        self.assertTrue(profiles.describe(FakeBedrock(), "in.example.desi-geo-2")["india_only"])
        apac = profiles.describe(FakeBedrock(), "apac.example.pan-asia-3")
        self.assertFalse(apac["india_only"])
        self.assertTrue(profiles.render(apac).endswith("-> can leave India"))

    def test_list_with_prefix_and_pages(self):
        b = FakeBedrock()
        self.assertEqual(profiles.list_ids(b, prefix="in."), ["in.example.desi-geo-2", "in.example.other-7"])
        self.assertEqual(b.list_calls[0]["typeEquals"], "SYSTEM_DEFINED")
        self.assertEqual(b.list_calls[1]["nextToken"], "n")

    def test_arn_region(self):
        self.assertEqual(profiles.arn_region("arn:aws:bedrock:ap-south-2::foundation-model/m"), "ap-south-2")
        self.assertEqual(profiles.arn_region("arn:aws:bedrock:::foundation-model/m"), "")
        self.assertIsNone(profiles.arn_region("nonsense"))


if __name__ == "__main__":
    unittest.main()
