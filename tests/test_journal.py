import sqlite3
import unittest

from valence_table.journal import Journal, MODES
from valence_table.matcher import Matcher


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.log = Journal()
        self.addCleanup(self.log.close)
        self.seed = [dict(profile="p", item="alpha", category="x", tier="mutable",
                          valence=1, note="A", version=1)]
        self.options = dict(matcher=Matcher(), category="x",
                            notes={str(i): f"Level {i}" for i in range(-3, 4)})

    def record(self, scene, observed=None, *, action="alpha", item="alpha", mode=MODES[0],
               valence=1, branch=None, version=1):
        result = dict(item=item, valence=valence, branch=branch, version=version, note="A")
        event = self.log.record("p", action, {"scene": scene}, result, mode)
        if observed is not None:
            self.log.observe(event["interaction"], observed)
        return event

    def miss(self, scene, observed=None, **kwargs):
        return self.record(scene, observed, valence=0, item=None, version=None, **kwargs)

    def grow(self):
        return self.log.grow(self.seed, **self.options)

    def test_modes_and_review(self):
        events = [self.miss(1, mode=m) for m in (*MODES, MODES[1])]
        self.assertEqual([e["review_required"] for e in events], [False, True, True, True])
        self.assertEqual(len({e["interaction"] for e in events}), 1)
        self.assertEqual(len({e["event_id"] for e in events}), 4)
        mapped = self.record(1, valence=0, mode=MODES[1])
        self.assertFalse(mapped["review_required"])
        self.assertNotEqual(mapped["interaction"], events[0]["interaction"])
        self.assertEqual(self.log.db.execute("SELECT count(*) FROM misses").fetchone()[0], 1)
        self.assertEqual(dict(self.log.db.execute(
            "SELECT mode, occurrences FROM preference_review_queue")), {MODES[1]: 2, MODES[2]: 1})
        with self.assertRaises(ValueError):
            self.record(2, mode="unknown")

    def test_event_isolation_and_replay(self):
        counts = self.log.counts
        key = ("p", "s", "a", "r")
        history = [dict(id=str(i), act=act) for i, act in enumerate(
            ("push", "deflect", "push", "offer", "deflect", "push", "offer"))]
        expected = {"push_count": 2, "offer_count": 2}
        self.assertEqual(counts(*key, history), expected)
        self.assertEqual(counts(*key, history), expected)
        for i in range(4):
            other = list(key)
            other[i] = "other"
            self.assertEqual(counts(*other), {"push_count": 0, "offer_count": 0})
        self.assertEqual(counts(*key, [dict(id="7", act="respect"), dict(id="8", act="push")]),
                         {"push_count": 0, "offer_count": 2})

    def test_conflicting_batch_is_atomic(self):
        key = ("p", "s", "a", "r")
        for bad in (dict(id="1", act="push"), dict(id="", act="offer"), dict(id="2", act="bad"),
                    dict(id="2", act="offer", scene="other")):
            with self.assertRaises(ValueError):
                self.log.counts(*key, [dict(id="1", act="offer"), bad])
            self.assertEqual(self.log.counts(*key)["offer_count"], 0)
        with self.assertRaises(ValueError):
            self.log.counts("p", "s", "", "r", [])

    def test_independent_observations_only(self):
        for i in range(8):
            self.record(i)
            ident = self.record(0, 3)["interaction"]
        for bad in (-1, 4, True, 2.5):
            with self.assertRaises(ValueError):
                self.log.observe(ident, bad)
        self.assertEqual(self.grow(), [])
        self.record(1, 3)
        self.record(2, 1)
        self.record(3, 3)
        self.record(4, 3)
        self.assertEqual(self.grow(), [])
        self.record(5, 3)
        change, = self.grow()
        self.assertEqual(change["evidence"], [4, 5, 6])
        self.assertEqual(self.log.rows(self.seed)[0]["valence"], 2)
        self.assertEqual(self.grow(), [])

    def test_cluster_acquisition_and_versioned_rollback(self):
        for i, action in enumerate(("omega", "Omega", "omega")):
            self.miss(i, -3, action=action)
        acquire, = self.grow()
        self.assertEqual(acquire["kind"], "acquire")
        learned = self.log.rows(self.seed)[1]
        self.assertEqual((learned["valence"], learned["aliases"]), (-1, ["Omega"]))
        for i in range(3):
            self.record(i, -3, action="omega", item="omega", valence=-1)
        drift, = self.grow()
        self.assertEqual(drift["kind"], "drift")
        self.assertEqual(self.log.rows(self.seed)[1]["valence"], -2)
        with self.assertRaises(ValueError):
            self.log.rollback(acquire["id"], self.seed)
        undo = self.log.rollback(drift["id"], self.seed)
        self.assertEqual(undo["version"], 3)
        self.assertEqual(self.log.rows(self.seed)[1]["valence"], -1)
        self.assertEqual(self.grow(), [])
        with self.assertRaises(sqlite3.IntegrityError):
            self.log.db.execute("DELETE FROM changes")

    def test_rollback_acquisition_masks_item(self):
        for i in range(3):
            self.miss(i, 2, action="omega")
        change, = self.grow()
        self.log.rollback(change["id"], self.seed)
        self.assertTrue(self.log.rows(self.seed)[1]["retired"])
        for i in range(3, 6):
            self.miss(i, 2, action="omega")
        self.assertEqual(self.grow(), [])

    def test_retire_and_restore(self):
        for i in range(5):
            self.record(i, -2)
        change, = self.grow()
        self.assertEqual(change["kind"], "retire")
        self.assertTrue(self.log.rows(self.seed)[0]["retired"])
        self.log.rollback(change["id"], self.seed)
        self.assertFalse(self.log.rows(self.seed)[0].get("retired"))
        self.assertEqual(self.grow(), [])
        with self.assertRaises(ValueError):
            self.log.rows([dict(self.seed[0], note="B")])
        core = [dict(self.seed[0], tier="core")]
        self.assertEqual(self.log.rows(core), core)

    def test_retire_after_five_across_incremental_reviews(self):
        kinds = []
        for i in range(5):
            row, = self.log.rows(self.seed)
            self.record(i, -2, valence=row["valence"], version=row["version"])
            changes = self.grow()
            kinds.extend(c["kind"] for c in changes)
        self.assertEqual(kinds, ["drift", "retire"])
        self.assertEqual(changes[0]["evidence"], [1, 2, 3, 4, 5])
        self.assertTrue(self.log.rows(self.seed)[0]["retired"])
        self.assertEqual(self.grow(), [])

    def test_neutral_observation_breaks_retirement_run(self):
        for i in range(3):
            self.record(i, -1)
        drift, = self.grow()
        for i, observation in enumerate((-1, 0, -1, -1), start=3):
            self.record(i, observation, valence=0, version=drift["version"])
            self.assertEqual(self.grow(), [])

    def test_rollback_breaks_retirement_run(self):
        for i in range(3):
            self.record(i, -1)
        drift, = self.grow()
        undo = self.log.rollback(drift["id"], self.seed)
        for i in range(3, 5):
            self.record(i, -1, version=undo["version"])
        self.assertEqual(self.grow(), [])

    def test_guarded_context_and_core_conflicts(self):
        for i in range(3):
            self.record(i, 3, branch=0)
            self.record(i, 3, valence=0)
        self.assertEqual(self.grow(), [])
        self.seed[0].update(tier="core", regex="omega")
        for i in range(3):
            self.record(i, -1)
            self.miss(i, 2, action="omega")
            self.miss(i, -2, action="alpha")
        self.assertEqual(self.grow(), [])

    def test_near_core_guard_on_miss(self):
        self.seed[0]["tier"] = "core"
        self.options["matcher"] = Matcher(match_threshold=1, core_near_threshold=0.1)
        for i in range(3):
            self.miss(i, 2, action="alpha beta")
        self.assertEqual(self.grow(), [])

    def test_incomplete_guidance_aborts_entire_batch(self):
        for i in range(3):
            self.record(i, 2)
            self.miss(i, -2, action="omega")
        del self.options["notes"]["-1"]
        with self.assertRaises(ValueError):
            self.grow()
        self.assertEqual(self.log.rows(self.seed), self.seed)
        self.options["notes"]["-1"] = "B"
        self.assertEqual([c["kind"] for c in self.grow()], ["drift", "acquire"])

    def test_profile_separation_and_direction_reset(self):
        for i, rating in enumerate((2, 2, -1, 2, 2)):
            self.miss(i, rating, action="omega")
        other = self.log.record("q", "omega", {"scene": 5},
                                dict(item=None, valence=0, branch=None, version=None, note="A"),
                                MODES[1])
        self.log.observe(other["interaction"], 3)
        self.assertEqual(self.grow(), [])
        self.miss(5, 3, action="omega")
        change, = self.grow()
        self.assertEqual(change["profile"], "p")
        self.assertEqual(change["evidence"], [4, 5, 7])
