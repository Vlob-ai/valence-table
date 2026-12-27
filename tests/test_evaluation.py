import io
import json
import subprocess
import sys
from types import SimpleNamespace
import unittest

import observer
from tests.test_engine import ROOT, table
from valence_table.evaluation import benchmark, check


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.probes = json.loads((ROOT / "examples/probes.json").read_text(encoding="utf-8"))

    def test_full_pairs(self):
        result = check(table(), self.probes, details=True)
        self.assertGreaterEqual(result["total"], 60)
        self.assertEqual(result["candidate_passed"], result["total"], result["failed"])
        self.assertLess(result["baseline_passed"], result["candidate_passed"])
        self.assertEqual(result["review_rows"], 6)
        self.assertEqual(len(result["pairs"]), result["total"])

    def test_same_table_and_wrong_note(self):
        probe = self.probes[0]
        probe["expected"]["note"] += "!"
        report = check(table(), [probe], baseline=table())
        self.assertEqual(report["failed"], [1])
        self.assertEqual(report["baseline_passed"], 0)

    def test_warm_scale(self):
        result = benchmark(table(), self.probes, [47, 92], 1)
        self.assertEqual(result["embedding_misses"], 0)
        self.assertEqual([r["n"] for r in result["runs"]], [result["queries"]] * 2)
        with self.assertRaises(ValueError):
            benchmark(table(), self.probes, [1], 1)

    def test_observer_subprocess(self):
        raw = subprocess.check_output([sys.executable, "-B", "observer.py", "--raw", "check"],
                                      cwd=ROOT, text=True)
        report = json.loads(raw)
        self.assertEqual(report["clocks"]["candidate"]["observer"]["n"], len(self.probes))
        self.assertEqual(report["durations_ms"]["worker"].keys(),
                         report["durations_ms"]["observer"].keys())

    def test_protocol_rejects_unpaired_duplicate_and_missing(self):
        with self.assertRaises(ValueError):
            observer.compare({"p": {"x": 1}}, {"p": {"y": 1}})
        ready = "@watch\tready\tp\t1\n"
        done = "@watch\tdone\tp\t1\n"
        for message in [done, ready, ready + done + ready, ready + ready]:
            with self.assertRaises(ValueError):
                observer.listen(SimpleNamespace(stdout=io.StringIO(message), stdin=io.StringIO()))
