"""Live checks against AWS's documentation, Hugging Face and (optionally) your AWS account.

    ERGOCHECK_LIVE=1                      fetch the AWS docs and the Ergo config from Hugging Face (free)
    ERGOCHECK_AWS_PROFILE=<profile>       also make free, read-only Bedrock and CloudTrail calls from Mumbai
    ERGOCHECK_PAID=1                      also send one short Ergo request (costs a fraction of a cent)

These tests pin the facts the companion article states as of 2 December 2026. A failure can mean AWS changed
something, which is worth knowing.
"""

import os
import unittest

from ergocheck import ask, fit, profiles, routes, trail

LIVE = os.environ.get("ERGOCHECK_LIVE") == "1"
AWS = os.environ.get("ERGOCHECK_AWS_PROFILE")
PAID = os.environ.get("ERGOCHECK_PAID") == "1"


@unittest.skipUnless(LIVE, "set ERGOCHECK_LIVE=1 to fetch AWS docs and Hugging Face")
class LiveDocs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = routes.survey("ap-south-1", today="2026-12-02")
        cls.mumbai = {r["model"]: r for r in cls.rows}

    def test_mumbai_totals_the_article_states(self):
        listed = [r["verdict"] for r in self.rows if r["listed"]]
        self.assertEqual({v: listed.count(v) for v in set(listed)},
                         {"STAYS IN INDIA": 48, "CHECK GEO": 1, "LEAVES INDIA": 30, "ENDED": 6})

    def test_no_table_on_the_page_is_unexplained(self):
        self.assertEqual([r["model"] for r in self.rows if r["verdict"] == "CHECK NOTE"], [])

    def test_ergo_is_global_only_from_mumbai(self):
        ergo = next(r for name, r in self.mumbai.items() if "Ergo" in name)
        self.assertEqual(ergo["verdict"], "LEAVES INDIA", "AWS may have added an India option for Ergo")
        self.assertEqual((ergo["in_region"], ergo["geo"], ergo["global"]), ([], [], True))

    def test_ergo_is_global_only_from_hyderabad(self):
        ergo = routes.survey("ap-south-2", match="ergo")[0]
        self.assertEqual(ergo["verdict"], "LEAVES INDIA")

    def test_an_india_geo_profile_exists_for_some_model(self):
        self.assertTrue(any(g["profile"].startswith("in.") and g["destinations"] == ["ap-south-1", "ap-south-2"]
                            for r in self.mumbai.values() for g in r["geo"]))

    def test_ergo_config_from_hugging_face(self):
        cfg = fit.hf_config("Amazon-FMR/Ergo")
        self.assertEqual(fit.layer_split(cfg), (16, 48))
        self.assertEqual(fit.kv_per_token(cfg, "bf16"), 64 * 1024)


@unittest.skipUnless(AWS, "set ERGOCHECK_AWS_PROFILE=<profile> for free read-only AWS calls")
class LiveAws(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import boto3
        cls.session = boto3.Session(profile_name=AWS, region_name="ap-south-1")

    def test_global_profile_reaches_any_region(self):
        d = profiles.describe(self.session.client("bedrock"), "global.amazon.ergo-1.0")
        self.assertTrue(d["any_region"])

    def test_no_india_only_ergo_profile_yet(self):
        ids = profiles.list_ids(self.session.client("bedrock"), prefix="in.")
        self.assertNotIn("in.amazon.ergo-1.0", ids, "AWS added an India profile for Ergo: update the article")

    def test_cloudtrail_lookup(self):
        start, end = trail.window(minutes=60)
        self.assertIsInstance(trail.lookup(self.session.client("cloudtrail"), start, end), list)


@unittest.skipUnless(AWS and PAID, "set ERGOCHECK_PAID=1 as well to send one short paid request")
class LivePaid(unittest.TestCase):
    def test_one_short_request(self):
        import boto3
        client = boto3.Session(profile_name=AWS, region_name="ap-south-1").client("bedrock-runtime")
        res = ask.converse_stream(client, "Reply with the single word: ready")
        self.assertFalse(res["empty_answer"])
        self.assertGreater(res["output_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
