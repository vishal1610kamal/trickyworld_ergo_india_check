import os
import unittest

from ergocheck import routes

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def read(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as fh:
        return fh.read()


class ParseCompat(unittest.TestCase):
    def setUp(self):
        self.models = {m["model"]: m for m in routes.parse_compat(read("models-region-compatibility.md"))}

    def test_models_and_providers(self):
        self.assertEqual(sorted(self.models), [
            "Ask-10", "Desi Geo-2", "Double-11", "Example Labs Wide-1", "Local Small-4", "No Card-6", "Old Timer-5",
            "Pan Asia-3", "Reel-9 (example.reel-9-v1:1)", "Retired-8", "Sunset-7"])
        self.assertEqual(self.models["Desi Geo-2"]["provider"], "Example Labs")
        self.assertEqual(self.models["Pan Asia-3"]["provider"], "Other Example Corp")
        self.assertEqual(self.models["Pan Asia-3"]["card"], "model-card-example-pan-asia-3.html")

    def test_glance_table_is_not_a_model(self):
        self.assertNotIn("How it works", str(self.models))

    def test_cells(self):
        mumbai = {o["option"]: o["state"] for o in self.models["Example Labs Wide-1"]["regions"]["ap-south-1"]}
        self.assertEqual(mumbai, {"In-Region (bedrock-runtime)": "no", "Geo (bedrock-runtime)": "no",
                                  "Global (bedrock-runtime)": "yes"})

    def test_four_column_header_with_two_endpoints(self):
        opts = self.models["Desi Geo-2"]["regions"]["ap-south-1"]
        self.assertEqual([(o["kind"], o["endpoint"], o["state"]) for o in opts],
                         [("in-region", "bedrock-mantle", "yes"), ("in-region", "bedrock-runtime", "no"),
                          ("geo", "bedrock-runtime", "yes"), ("global", "bedrock-runtime", "yes")])

    def test_check_mark_counts_as_yes(self):
        opts = self.models["Pan Asia-3"]["regions"]["ap-south-1"]
        self.assertEqual([o["state"] for o in opts], ["no", "yes", "no"])

    def test_free_text_cell_is_a_note(self):
        o = self.models["Old Timer-5"]["regions"]["ap-south-1"][0]
        self.assertEqual((o["state"], o["note"], o["eol"]), ("note", "Legacy (EOL: 2026-11-26)", "2026-11-26"))
        o = self.models["Sunset-7"]["regions"]["ap-south-1"][2]
        self.assertEqual((o["state"], o["eol"]), ("note", "2027-04-08"))
        o = self.models["Ask-10"]["regions"]["ap-south-1"][0]
        self.assertEqual((o["state"], o["note"], o["eol"]), ("note", "Coming soon", None))

    def test_heading_without_a_link_is_its_own_model(self):
        # AWS gives retired models a plain heading; their rows must not land on the model above
        self.assertIsNone(self.models["Retired-8"]["card"])
        self.assertEqual(self.models["Retired-8"]["regions"]["us-east-1"][0]["state"], "yes")
        self.assertEqual(self.models["Sunset-7"]["regions"]["us-east-1"][0]["state"], "no")

    def test_heading_with_a_model_id(self):
        self.assertEqual(self.models["Reel-9 (example.reel-9-v1:1)"]["card"], "model-card-example-reel-9.md")

    def test_a_model_listed_twice_is_merged(self):
        regions = self.models["Local Small-4"]["regions"]
        self.assertEqual([regions[r][0]["state"] for r in ("ap-south-1", "ap-southeast-2")], ["yes", "yes"])
        self.assertFalse(self.models["Local Small-4"]["stray"])

    def test_merge_prefers_yes_over_text_over_no(self):
        def o(state):
            return [{"option": "Geo", "state": state}]
        for old, new, want in (("no", "note", "note"), ("note", "no", "note"), ("note", "yes", "yes"), ("yes", "no", "yes")):
            self.assertEqual(routes._merge(o(old), o(new))[0]["state"], want)

    def test_second_table_under_one_heading_is_flagged(self):
        self.assertTrue(self.models["Double-11"]["stray"])

    def test_bold_lines_before_the_first_provider_are_not_models(self):
        md = "# Page\n\n**Process for something**\n\n| **Region** | **Global** |\n| --- | --- |\n| ap-south-1 | ✓ |\n"
        self.assertEqual(routes.parse_compat(md), [])


class ParseCardGeos(unittest.TestCase):
    def test_bold_geo_sections_and_capital_i(self):
        geos = routes.parse_card_geos(read("model-card-example-desi-geo-2.md"))
        self.assertEqual([(g["geo"], g["profile"]) for g in geos],
                         [("US", "us.example.desi-geo-2"), ("India", "in.example.desi-geo-2")])
        self.assertEqual(geos[1]["routes"], {"ap-south-1": ["ap-south-1", "ap-south-2"],
                                             "ap-south-2": ["ap-south-1", "ap-south-2"]})

    def test_global_details_table_does_not_leak_into_last_geo(self):
        india = routes.parse_card_geos(read("model-card-example-desi-geo-2.md"))[1]
        self.assertNotIn("ap-northeast-1", str(india["routes"]))

    def test_heading_style_and_section_end(self):
        geos = routes.parse_card_geos(read("model-card-example-wide-1.md"))
        self.assertEqual(len(geos), 1)
        self.assertEqual(geos[0]["profile"], "us.example.wide-1")
        self.assertEqual(geos[0]["routes"], {"us-east-1": ["us-east-2"], "us-east-2": ["us-east-2"]})

    def test_card_without_geo(self):
        self.assertEqual(routes.parse_card_geos(read("model-card-example-local-small-4.md")), [])


class Survey(unittest.TestCase):
    def setUp(self):
        self.src = routes.DocsSource(folder=FIX)

    def by_model(self, region, today="2026-12-02"):
        return {r["model"]: r for r in routes.survey(region, self.src, today=today)}

    def test_mumbai_verdicts(self):
        r = self.by_model("ap-south-1")
        self.assertEqual(r["Example Labs Wide-1"]["verdict"], "LEAVES INDIA")
        self.assertTrue(r["Example Labs Wide-1"]["global"])
        self.assertEqual(r["Desi Geo-2"]["verdict"], "STAYS IN INDIA")
        self.assertEqual(r["Desi Geo-2"]["india_only"],
                         ["In-Region (bedrock-mantle)", "in.example.desi-geo-2 -> ap-south-1, ap-south-2"])
        self.assertEqual(r["Pan Asia-3"]["verdict"], "LEAVES INDIA")  # Geo tick, but the geography is Asia Pacific
        self.assertEqual(r["Pan Asia-3"]["geo"][0]["destinations"], ["ap-south-1", "ap-northeast-1", "ap-southeast-1"])
        self.assertEqual(r["Local Small-4"]["verdict"], "STAYS IN INDIA")
        self.assertEqual(r["Old Timer-5"]["verdict"], "ENDED")
        self.assertEqual(r["Old Timer-5"]["ended"], ["In-Region (bedrock-runtime): Legacy (EOL: 2026-11-26)"])
        self.assertEqual(r["No Card-6"]["verdict"], "CHECK GEO")  # card missing: never guess

    def test_legacy_option_counts_until_its_end_date(self):
        r = self.by_model("ap-south-1")["Sunset-7"]
        self.assertEqual((r["verdict"], r["global"], r["legacy_until"]), ("LEAVES INDIA", True, "2027-04-08"))
        self.assertEqual(routes.describe(r, "ap-south-1"), "global only  (legacy: ends 2027-04-08)")
        self.assertEqual(self.by_model("ap-south-1", "2027-04-08")["Sunset-7"]["verdict"], "LEAVES INDIA")
        self.assertEqual(self.by_model("ap-south-1", "2027-04-09")["Sunset-7"]["verdict"], "ENDED")
        r = self.by_model("ap-south-1", "2026-11-01")["Old Timer-5"]
        self.assertEqual((r["verdict"], r["legacy_until"]), ("STAYS IN INDIA", "2026-11-26"))

    def test_retired_model(self):
        r = self.by_model("ap-south-1")["Retired-8"]
        self.assertEqual(r["verdict"], "ENDED")
        self.assertIn("past its end-of-life date: In-Region (bedrock-runtime): EOL: 2026-07-30",
                      routes.describe(r, "ap-south-1"))

    def test_text_without_a_date_is_never_guessed(self):
        r = self.by_model("ap-south-1")["Ask-10"]
        self.assertEqual(r["verdict"], "CHECK NOTE")
        self.assertEqual(routes.describe(r, "ap-south-1"), "read the page yourself: In-Region: Coming soon")

    def test_two_tables_under_one_heading_is_never_called_safe(self):
        r = self.by_model("ap-south-1")["Double-11"]
        self.assertEqual(r["verdict"], "CHECK NOTE")
        self.assertIn("two tables under one heading", routes.describe(r, "ap-south-1"))

    def test_hyderabad(self):
        r = self.by_model("ap-south-2")
        self.assertEqual(r["Desi Geo-2"]["verdict"], "STAYS IN INDIA")
        self.assertEqual(r["Local Small-4"]["verdict"], "NOT OFFERED")
        self.assertFalse(r["Pan Asia-3"]["listed"])

    def test_outside_india_uses_region_wording(self):
        r = self.by_model("us-east-1")
        self.assertEqual(r["Example Labs Wide-1"]["verdict"], "LEAVES REGION")
        self.assertEqual(routes.describe(r["Example Labs Wide-1"], "us-east-1"),
                         "us.example.wide-1 -> us-east-2; global (any commercial Region)")

    def test_unlisted_region_is_not_offered(self):
        r = self.by_model("me-central-1")
        self.assertEqual(r["Example Labs Wide-1"]["verdict"], "NOT OFFERED")

    def test_match_filter(self):
        rows = routes.survey("ap-south-1", self.src, match="desi")
        self.assertEqual([r["model"] for r in rows], ["Desi Geo-2"])

    def test_render(self):
        rows = routes.survey("ap-south-1", self.src, today="2026-12-02")
        text = routes.render(rows, "ap-south-1")
        lines = text.splitlines()
        self.assertTrue(lines[0].startswith("Amazon Bedrock models seen from ap-south-1 (Mumbai)"))
        self.assertTrue(lines[1].startswith("STAYS IN INDIA"))
        self.assertIn("Example Labs Wide-1", text)
        self.assertIn("global only", text)
        self.assertNotIn("Old Timer-5", text)  # past its end date: hidden unless --all
        self.assertIn("Totals for 11 models with a row for ap-south-1 (Mumbai): stays in india 2, check geo 1, check note 2, "
                      "leaves india 3, ended 2, not offered 1", text)
        everything = routes.render(rows, "ap-south-1", True)
        self.assertIn("ENDED           Other Example Corp Old Timer-5", everything)
        self.assertIn("Totals for 11 models: ", everything)

    def test_one_model_has_no_totals_line(self):
        text = routes.render(routes.survey("ap-south-1", self.src, match="wide", today="2026-12-02"), "ap-south-1")
        self.assertEqual(text.splitlines(), [
            "Amazon Bedrock models seen from ap-south-1 (Mumbai), per AWS's Regional availability page",
            "LEAVES INDIA    Example Labs Wide-1  global only"])

    def test_display_name_drops_repeated_provider(self):
        self.assertEqual(routes.display_name({"provider": "Amazon", "model": "Amazon Ergo-1.0"}), "Amazon Ergo-1.0")
        self.assertEqual(routes.display_name({"provider": "Example Labs", "model": "Desi Geo-2"}),
                         "Example Labs Desi Geo-2")

    def test_fetches_from_aws_by_default(self):
        seen = []

        def fetch(url):
            seen.append(url)
            return read(os.path.basename(url))

        src = routes.DocsSource(base="https://docs.example/", fetch=fetch)
        rows = routes.survey("ap-south-1", src, match="desi")
        self.assertEqual(rows[0]["verdict"], "STAYS IN INDIA")
        self.assertEqual(seen, ["https://docs.example/models-region-compatibility.md",
                                "https://docs.example/model-card-example-desi-geo-2.md"])
        self.assertTrue(routes.DocsSource().base.startswith("https://docs.aws.amazon.com/bedrock/latest/userguide/"))


if __name__ == "__main__":
    unittest.main()
