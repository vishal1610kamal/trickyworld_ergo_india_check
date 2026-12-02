import gzip
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone

from ergocheck import trail

# Identity fields use the documentation placeholders from AWS's own examples; none of them may reach the output.
IDENTITY = {"type": "IAMUser", "principalId": "AROAICFHPEXAMPLE", "arn": "arn:aws:iam::111122223333:user/userxyz",
            "accountId": "111122223333", "accessKeyId": "AKIAIOSFODNN7EXAMPLE", "userName": "userxyz"}


def call(req_id, name="Converse", region="ap-south-1", model="global.amazon.ergo-1.0", inference="ap-south-1",
         error=None, when="2026-12-02T06:00:00Z"):
    ev = {"eventVersion": "1.08", "userIdentity": IDENTITY, "eventTime": when, "eventSource": "bedrock.amazonaws.com",
          "eventName": name, "awsRegion": region, "sourceIPAddress": "192.0.2.0", "userAgent": "Boto3/1.0",
          "requestParameters": {"modelId": model}, "responseElements": None, "requestID": req_id,
          "eventID": "evt-" + req_id, "readOnly": True, "eventType": "AwsApiCall", "managementEvent": True,
          "recipientAccountId": "111122223333", "eventCategory": "Management"}
    if inference:
        ev["additionalEventData"] = {"inferenceRegion": inference}
    if error:
        ev["errorCode"] = error
    return ev


def completion(parent, inference="eu-west-1", tin=120, tout=480, region="ap-south-1", when="2026-12-02T06:00:09Z",
               key="AdditionalEventData"):
    return {"eventVersion": "1.08", "userIdentity": IDENTITY, "eventTime": when,
            "eventSource": "bedrock.amazonaws.com", "eventName": "ConverseStream", "awsRegion": region,
            "sourceIPAddress": "192.0.2.0", "requestID": "c-" + parent, "eventID": "e-" + parent,
            "eventType": "AwsServiceEvent", "recipientAccountId": "111122223333",
            "serviceEventDetails": {"parentRequestId": parent,
                                    key: {"additionalEntries": {"inferenceRegion": inference, "inputTokens": tin,
                                                                "outputTokens": tout}}},
            "resources": [{"type": "AWS::Bedrock::Model",
                           "ARN": "arn:aws:bedrock:ap-south-1::foundation-model/amazon.ergo-1.0"}]}


def sample():
    return [
        call("r1", when="2026-12-02T06:00:00Z"),
        call("r2", name="ConverseStream", inference=None, when="2026-12-02T06:01:00Z"),
        completion("r2", when="2026-12-02T06:01:12Z"),
        call("r3", error="ThrottlingException", when="2026-12-02T06:02:00Z"),
        call("r4", name="ListFoundationModels", model=None, inference=None),
        {"eventSource": "s3.amazonaws.com", "eventName": "Converse", "eventType": "AwsApiCall"},
        call("r5", model="in.example.desi-geo-2", inference="ap-south-2", when="2026-12-02T06:03:00Z"),
    ]


class Fields(unittest.TestCase):
    def test_inference_region_both_shapes(self):
        self.assertEqual(trail.inference_region(call("x", inference="us-east-2")), "us-east-2")
        self.assertEqual(trail.inference_region(completion("x", inference="ap-northeast-1")), "ap-northeast-1")
        self.assertEqual(trail.inference_region(completion("x", key="additionalEventData")), "eu-west-1")
        self.assertIsNone(trail.inference_region(call("x", inference=None)))

    def test_model_from_request_or_resources(self):
        self.assertEqual(trail.model_of(call("x")), "global.amazon.ergo-1.0")
        self.assertEqual(trail.model_of(call("x", model="arn:aws:bedrock:ap-south-1:111122223333:"
                                                     "inference-profile/global.amazon.ergo-1.0")),
                         "global.amazon.ergo-1.0")
        self.assertEqual(trail.model_of(completion("x")), "amazon.ergo-1.0")

    def test_tokens(self):
        self.assertEqual(trail.tokens(completion("x", tin=7, tout=9)), (7, 9))
        self.assertEqual(trail.tokens(call("x")), (None, None))


class Invocations(unittest.TestCase):
    def setUp(self):
        self.rows = trail.invocations(sample())

    def test_only_api_calls_count(self):
        self.assertEqual([r["event"] for r in self.rows], ["Converse", "ConverseStream", "Converse", "Converse"])

    def test_completion_fills_region_and_tokens(self):
        stream = self.rows[1]
        self.assertEqual(stream["inference_region"], "eu-west-1")
        self.assertEqual((stream["input_tokens"], stream["output_tokens"]), (120, 480))
        self.assertEqual(stream["model"], "global.amazon.ergo-1.0")
        self.assertTrue(stream["stream_completed"])

    def test_summary(self):
        s = trail.summarize(self.rows)
        self.assertEqual((s["invocations"], s["failed"], s["succeeded"]), (4, 1, 3))
        self.assertEqual(s["by_inference_region"], {"ap-south-1": 1, "eu-west-1": 1, "ap-south-2": 1})
        self.assertEqual(s["outside_india"], 1)
        self.assertEqual((s["input_tokens"], s["output_tokens"]), (120, 480))

    def test_match(self):
        rows = trail.invocations(sample(), match="ERGO")
        self.assertEqual(len(rows), 3)
        self.assertNotIn("in.example.desi-geo-2", [r["model"] for r in rows])

    def test_orphan_completion_is_kept_and_labelled(self):
        rows = trail.invocations([completion("gone", inference="us-west-2")])
        self.assertEqual(rows[0]["event"], "ConverseStream (completion only)")
        self.assertEqual(rows[0]["inference_region"], "us-west-2")

    def test_unknown_region_is_reported_not_guessed(self):
        s = trail.summarize(trail.invocations([call("a", inference=None)]))
        self.assertEqual((s["region_unknown"], s["outside_india"]), (1, 0))
        self.assertIn("1 with no Region recorded", trail.render([], s, show_rows=False))

    def test_no_identities_in_output(self):
        text = json.dumps(self.rows) + trail.render(self.rows, trail.summarize(self.rows))
        for secret in ("111122223333", "userxyz", "AKIA", "192.0.2.0", "r1", "evt-"):
            self.assertNotIn(secret, text.replace("Converse", ""))

    def test_render(self):
        text = trail.render(self.rows, trail.summarize(self.rows))
        self.assertIn("called ap-south-1 -> ran in eu-west-1  in 120 / out 480 tokens", text)
        self.assertIn("ERROR ThrottlingException", text)
        self.assertIn("ran in ap-south-1 (Mumbai): 1  (India)", text)
        self.assertIn("ran in eu-west-1: 1  (outside India)", text)
        self.assertIn("Outside India: 1 of 3", text)

    def test_datetime_event_time(self):
        ev = call("d")
        ev["eventTime"] = datetime(2026, 12, 2, 11, 30, tzinfo=timezone.utc)
        self.assertEqual(trail.invocations([ev])[0]["time"], "2026-12-02T11:30:00Z")


class Reading(unittest.TestCase):
    def test_shapes(self):
        events = sample()
        lookup = {"Events": [{"EventName": e.get("eventName"), "CloudTrailEvent": json.dumps(e)} for e in events]}
        for text in (json.dumps(events), json.dumps({"Records": events}), json.dumps(lookup),
                     "\n".join(json.dumps(e) for e in events)):
            self.assertEqual(len(trail.read_text(text)), len(events))
        self.assertEqual(trail.read_text("  "), [])

    def test_paths_and_gzip(self):
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "AWSLogs", "ap-south-1")
            os.makedirs(sub)
            with open(os.path.join(sub, "a.json.gz"), "wb") as fh:
                fh.write(gzip.compress(json.dumps({"Records": sample()[:3]}).encode()))
            with open(os.path.join(d, "b.jsonl"), "w") as fh:
                fh.write(json.dumps(call("z")) + "\n")
            with open(os.path.join(d, "notes.txt"), "w") as fh:
                fh.write("ignored")
            self.assertEqual(len(trail.read_paths([d])), 4)

    def test_lookup_pages(self):
        class Client:
            def __init__(self):
                self.calls = []

            def lookup_events(self, **kw):
                self.calls.append(kw)
                if "NextToken" not in kw:
                    return {"Events": [{"CloudTrailEvent": json.dumps(call("p1"))}], "NextToken": "t2"}
                return {"Events": [{"CloudTrailEvent": json.dumps(call("p2"))}]}

        c = Client()
        start, end = trail.window(minutes=30, end=datetime(2026, 12, 2, 7, 0, tzinfo=timezone.utc))
        events = trail.lookup(c, start, end, sleep=0)
        self.assertEqual([e["requestID"] for e in events], ["p1", "p2"])
        self.assertEqual(c.calls[0]["LookupAttributes"],
                         [{"AttributeKey": "EventSource", "AttributeValue": "bedrock.amazonaws.com"}])
        self.assertEqual(c.calls[0]["StartTime"], datetime(2026, 12, 2, 6, 30, tzinfo=timezone.utc))
        self.assertEqual(c.calls[1]["NextToken"], "t2")


if __name__ == "__main__":
    unittest.main()
