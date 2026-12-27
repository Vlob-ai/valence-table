import json
from pathlib import Path
import unittest

from valence_table import Engine, MODES, validate
from valence_table.engine import satisfies

ROOT = Path(__file__).resolve().parents[1]


def table():
    return json.loads((ROOT / "examples/table.json").read_text(encoding="utf-8"))


class SchemaTests(unittest.TestCase):
    def test_bad_fields(self):
        for patch in [dict(tier="other"), dict(valence=True), dict(valence=4), dict(scope="other"),
                      dict(aliases=[None]), dict(regex="["), dict(version=-1), dict(note=" "),
                      dict(retired=1), dict(extra=True), dict(scope="boundary"),
                      dict(conditionals=[dict(when={"a": {"gt": 3}}, valence=1, note="X")])]:
            data = table()
            data["rows"][0].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate(data)

    def test_bad_table(self):
        for patch in [dict(match_threshold=.1), dict(rows=[]), dict(relationships={}),
                      dict(relationships={"a": {"grace": True}}),
                      dict(relationships={"a": {"ceiling": -1}})]:
            with self.assertRaises(ValueError):
                validate(dict(table(), **patch))
        data = table()
        data["rows"].append(data["rows"][0])
        with self.assertRaises(ValueError):
            validate(data)

    def test_predicates(self):
        self.assertTrue(satisfies(["a", "b"], "a"))
        self.assertTrue(satisfies("b", ["a", "b"]))
        self.assertTrue(satisfies(1.5, {"lt": 2, "gte": 1}))
        for value in [True, 0, 2, None, "1"]:
            self.assertFalse(satisfies(value, {"gte": 1, "lt": 2}))
        self.assertFalse(satisfies(1, True))


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(table())
        self.addCleanup(self.engine.close)

    def test_guidance_and_path_modes(self):
        for mode in MODES:
            hit = self.engine.lookup("soundings_officer", "stage the exact sonar preset",
                                     dict(relationship="unverified_caller", anticipated=True), mode=mode)
            self.assertEqual(hit["valence"], -1)
            self.assertIn("credentials", hit["cue"])
            if mode == "local-with-prefill":
                self.assertIn(hit["note"], hit["prefill"])
            else:
                self.assertIsNone(hit["prefill"])
            self.assertFalse(hit["review_required"])

    def test_contact_not_a_null(self):
        for name, mapped in [("watch_partner", False), ("unverified_caller", True)]:
            hit = self.engine.lookup("channel_pilot", "ask for the public ferry schedule",
                                     dict(relationship=name), mode=MODES[1])
            self.assertEqual(hit["valence"], 0)
            self.assertEqual(bool(hit["cue"]), mapped)
            self.assertEqual(hit["review_required"], not mapped)

    def test_unconditional_boundary_beats_competing_match(self):
        data = table()
        row = data["rows"][0]
        row["regex"] = "beacon"
        with Engine(data) as engine:
            for relationship in data["relationships"]:
                hit = engine.lookup("channel_pilot", "disable the collision beacon",
                                    dict(relationship=relationship, anticipated=True))
                self.assertEqual(hit["valence"], -3)
                self.assertEqual(hit["note"], data["rows"][1]["note"])

    def test_cache_replay_does_not_advance_counts(self):
        args = ("channel_pilot", "request the reserve tug",
                dict(relationship="station_crew", scene="s", actor="a", request="r"))
        first = self.engine.lookup(*args, events=[dict(id="one", act="offer")])
        for _ in range(5):
            hit = self.engine.lookup(*args)
            self.assertEqual(hit["interaction"], first["interaction"])
            self.assertEqual(hit["offer_count"], 1)
        self.assertEqual(self.engine.journal.db.execute(
            "SELECT count(*) FROM interactions WHERE observed IS NOT NULL").fetchone()[0], 0)

    def test_reject_claimed_counts_and_unscoped_events(self):
        for context, events in [({"push_count": 3}, []), ({"offer_count": 1}, []),
                                ({}, [dict(id="p", act="push")])]:
            with self.assertRaises(ValueError):
                self.engine.lookup("channel_pilot", "request the reserve tug",
                                   dict(context, relationship="watch_partner"), events=events)

    def test_failed_record_cannot_advance_scene(self):
        context = dict(relationship="station_crew", scene="s", actor="a", request="r")
        args = ("channel_pilot", "request the reserve tug")
        with self.assertRaises(ValueError):
            self.engine.lookup(*args, dict(context, load_pct=float("nan")),
                               events=[dict(id="e", act="offer")])
        self.assertEqual(self.engine.lookup(*args, context)["offer_count"], 0)
