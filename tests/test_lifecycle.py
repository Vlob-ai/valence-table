import unittest

from examples.lifecycle import run


class HarborLifecycleTest(unittest.TestCase):
    def test_review_through_rollback(self):
        result = run()
        self.assertEqual(result["initial_review_count"], 3)
        self.assertEqual(
            [(c["kind"], c["version"]) for c in result["changes"]],
            [("acquire", 1), ("drift", 2), ("retire", 3), ("rollback", 4)],
        )
        self.assertEqual(result["trial_valence"], 1)
        self.assertEqual(result["recommended_valence"], 2)
        self.assertIsNone(result["retired_item"])
        self.assertTrue(result["retired_review_required"])
        self.assertEqual(result["restored_item"], result["action"])
        self.assertEqual(result["restored_valence"], 2)
