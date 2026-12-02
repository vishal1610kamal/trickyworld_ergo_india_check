import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest

from ergocheck import cli
from tests.test_ask_profiles import STREAM, FakeBedrock, FakeRuntime
from tests.test_trail import call, completion

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def run(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli.main(list(argv))
    return code, out.getvalue()


class FakeBoto3(types.ModuleType):
    """A boto3 stand-in: Session(...).client(name) returns the fake for that service."""

    def __init__(self, clients):
        super().__init__("boto3")
        self.clients, self.sessions = clients, []

    def Session(self, profile_name=None, region_name=None):  # noqa: N802 (boto3's name)
        self.sessions.append((profile_name, region_name))
        fake = self

        class Session:
            def client(self, name, region_name=None):
                return fake.clients[name]

        return Session()


class WithFakeBoto3(unittest.TestCase):
    def install(self, **clients):
        fake = FakeBoto3(clients)
        saved = sys.modules.get("boto3")
        sys.modules["boto3"] = fake
        self.addCleanup(lambda: sys.modules.__setitem__("boto3", saved) if saved else sys.modules.pop("boto3"))
        return fake


class Offline(unittest.TestCase):
    def test_cost(self):
        code, out = run("cost", "--input", "1000000", "--output", "1000000", "--model", "us.amazon.ergo-1.0")
        self.assertEqual(code, 0)
        self.assertIn("us profile", out)
        self.assertIn("total        $4.400000", out)

    def test_cost_json(self):
        _, out = run("cost", "--input", "10", "--output", "10", "--json")
        self.assertEqual(json.loads(out)["profile"], "global")

    def test_fit(self):
        code, out = run("fit", "--config", os.path.join(FIX, "config-ergo-shape.json"), "--context", "1048576",
                        "--kv-dtype", "bf16", "--gpu-mem", "141", "--gpus", "8")
        self.assertEqual(code, 0)
        self.assertIn("Weights: 626.1 GB", out)
        self.assertIn("KV cache for 1 x 1,048,576 tokens: 68.8 GB (64.1 GiB)", out)

    def test_fit_weights_override(self):
        _, out = run("fit", "--config", os.path.join(FIX, "config-ergo-shape.json"), "--weights-gb", "100", "--json")
        self.assertEqual(json.loads(out)["weights_bytes"], 100 * 10 ** 9)

    def test_routes_from_saved_docs(self):
        code, out = run("routes", "--docs-dir", FIX, "--model", "wide")
        self.assertEqual(code, 0)
        self.assertIn("LEAVES INDIA    Example Labs Wide-1  global only", out)

    def test_routes_json(self):
        _, out = run("routes", "--docs-dir", FIX, "--region", "ap-south-2", "--json")
        verdicts = {r["model"]: r["verdict"] for r in json.loads(out)}
        self.assertEqual(verdicts["Desi Geo-2"], "STAYS IN INDIA")

    def test_trail_from_file_and_exit_code(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "events.json")
            with open(path, "w") as fh:
                json.dump({"Records": [call("a"), call("b", name="ConverseStream", inference=None),
                                       completion("b", inference="us-east-1")]}, fh)
            code, out = run("trail", "--file", path)
            self.assertEqual(code, 0)
            self.assertIn("Outside India: 1 of 2", out)
            code, _ = run("trail", "--file", path, "--fail-outside-india", "--quiet")
            self.assertEqual(code, 1)

    def test_version(self):
        with self.assertRaises(SystemExit) as cm, contextlib.redirect_stdout(io.StringIO()):
            cli.main(["--version"])
        self.assertEqual(cm.exception.code, 0)


class WithAws(WithFakeBoto3):
    def test_ask_uses_profile_and_region(self):
        runtime = FakeRuntime(STREAM)
        fake = self.install(**{"bedrock-runtime": runtime})
        code, out = run("ask", "--prompt", "Reverse a string", "--aws-profile", "ergo-test", "--effort", "low",
                        "--json")
        self.assertEqual(code, 0)
        self.assertEqual(fake.sessions, [("ergo-test", "ap-south-1")])
        res = json.loads(out)
        self.assertEqual(res["source_region"], "ap-south-1")
        self.assertEqual(runtime.kwargs["additionalModelRequestFields"], {"reasoning_effort": "low"})

    def test_ask_bearer_needs_key(self):
        saved = os.environ.pop("AWS_BEARER_TOKEN_BEDROCK", None)
        self.addCleanup(lambda: saved and os.environ.__setitem__("AWS_BEARER_TOKEN_BEDROCK", saved))
        with self.assertRaises(SystemExit) as cm:
            run("ask", "--prompt", "x", "--bearer")
        self.assertIn("AWS_BEARER_TOKEN_BEDROCK", str(cm.exception))

    def test_profiles(self):
        self.install(bedrock=FakeBedrock())
        _, out = run("profiles")
        self.assertIn("global.amazon.ergo-1.0", out)
        self.assertIn("any supported commercial Region", out)
        _, out = run("profiles", "--list", "in.", "--json")
        self.assertEqual(json.loads(out), ["in.example.desi-geo-2", "in.example.other-7"])

    def test_trail_lookup(self):
        class CloudTrail:
            def lookup_events(self, **kw):
                return {"Events": [{"CloudTrailEvent": json.dumps(call("z", inference="ap-south-2"))}]}

        self.install(cloudtrail=CloudTrail())
        code, out = run("trail", "--minutes", "15", "--quiet")
        self.assertEqual(code, 0)
        self.assertIn("ran in ap-south-2 (Hyderabad): 1  (India)", out)
        self.assertIn("Outside India: 0 of 1", out)


class NoBoto3(unittest.TestCase):
    def test_friendly_message(self):
        saved = sys.modules.get("boto3")
        sys.modules["boto3"] = None  # makes "import boto3" raise ImportError
        try:
            with self.assertRaises(SystemExit) as cm:
                run("profiles")
        finally:
            if saved is not None:
                sys.modules["boto3"] = saved
            else:
                sys.modules.pop("boto3", None)
        self.assertIn("pip install boto3", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
