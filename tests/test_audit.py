import unittest

from scripts.audit_identifiers import inspect, patterns


class AuditTests(unittest.TestCase):
    def test_private_data_and_filename_boundaries(self):
        rules = patterns(["marker", "two words"])
        for example in ["_MARKER.json", "Two Words!", "x" + ":/folder",
                        "u" + "@example.org", "ghp_" + "x" * 30,
                        "secret" + "= " + "0" * 16]:
            self.assertTrue(inspect(example.encode(), rules))
        self.assertFalse(inspect(b"bookmarker", rules))
        for payload in (b"a\0b", b"\xff"):
            self.assertTrue(inspect(payload, rules))
