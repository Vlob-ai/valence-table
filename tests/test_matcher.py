import math
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from valence_table.matcher import HashingNgramEmbedder, Matcher, MiniLMEmbedder


class Scores:
    """Synthetic unit vectors with known cosine against the query."""

    def __init__(self, **values):
        self.values = {"query": 1.0, **values}
        self.calls = []

    def encode(self, text):
        self.calls.append(text)
        score = self.values[text]
        return [score, math.sqrt(1 - score**2)]


class MatcherTests(unittest.TestCase):
    def setUp(self):
        self.core = dict(item="alpha", tier="core")
        self.seed = dict(item="beta", tier="mutable")
        self.learned = dict(item="gamma", tier="mutable", acquired=True)
        self.rows = [self.learned, self.seed, self.core]

    def test_winner_uses_best_alias_and_stable_tie_order(self):
        matcher = Matcher(Scores(alpha=0.1, beta=0.8, alternate=0.8))
        self.core["aliases"] = ["alternate"]
        second = dict(item="beta", tier="core")
        self.assertIs(matcher.match("query", [self.core, second])[1], self.core)
        self.assertIs(matcher.match("query", [second, self.core])[1], second)

    def test_thresholds_and_empty_scan(self):
        with self.assertRaises(ValueError):
            Matcher(match_threshold=0.3, core_near_threshold=0.4)
        matcher = Matcher(Scores(alpha=0.1, beta=0.5, gamma=0.5))
        self.assertEqual(matcher.match("query", []), (0, None))
        self.assertEqual(matcher.match("query", self.rows), (0.5, None))
        self.assertEqual(matcher.match("query", [self.core])[1], None)

    def test_core_hit_and_near_guard_against_both_kinds_of_mutable(self):
        for competitor in (self.seed, self.learned):
            rows = [competitor, self.core]
            for score, expected in [(0.8, self.core), (0.5, None), (0.4, competitor)]:
                matcher = Matcher(Scores(alpha=score, beta=0.9, gamma=0.9))
                self.assertIs(matcher.match("query", rows)[1], expected)

    def test_exact_alias_cannot_clear_near_guard(self):
        matcher = Matcher(Scores(alpha=0.5, beta=0.9, gamma=0.9))
        for row in [self.seed, self.learned]:
            row["aliases"] = ["query"]
            self.assertIsNone(matcher.match("query", [self.core, row])[1])

    def test_learned_winner_yields_to_seed_and_retired_winner_masks(self):
        matcher = Matcher(Scores(alpha=0.2, beta=0.7, gamma=0.9))
        self.assertIs(matcher.rank("query", self.rows)[0][1], self.learned)
        self.assertIs(matcher.match("query", self.rows)[1], self.seed)
        self.learned["retired"] = True
        self.assertIsNone(matcher.match("query", self.rows)[1])

    def test_regex_overrides_exact_alias_but_preserves_core_hit(self):
        matcher = Matcher(Scores(alpha=0.8, beta=0.1))
        self.seed["regex"] = "^QUE"
        exact = dict(item="query", tier="mutable")
        self.assertEqual(matcher.match("query", [exact, self.seed]), (1, self.seed))
        self.assertIs(matcher.match("query", [self.seed, self.core])[1], self.core)

    def test_cache_contains_vectors_only(self):
        encoder = Scores(alpha=0.8)
        matcher = Matcher(encoder)
        self.assertIs(matcher.match("query", [self.core])[1], self.core)
        self.core["retired"] = True
        self.assertIsNone(matcher.match("query", [self.core])[1])
        self.assertEqual(encoder.calls, ["query", "alpha"])
        matcher.clear_cache()
        matcher.similarity("query", "alpha")
        self.assertEqual(len(encoder.calls), 4)

    def test_hashing_is_normalized_unicode_aware_and_reproducible(self):
        a = HashingNgramEmbedder().encode("Ｆirst    SECOND")
        b = HashingNgramEmbedder().encode("first second")
        np.testing.assert_array_equal(a, b)
        self.assertAlmostEqual(np.linalg.norm(a), 1, places=6)
        matcher = Matcher()
        self.assertGreater(matcher.similarity("first second", "first seconds"),
                           matcher.similarity("first second", "xyz"))

    def test_bad_encoder_output(self):
        for vector in [[0, 0], [float("nan")], [[1, 2]]]:
            with self.assertRaises(ValueError):
                Matcher(Mock(encode=Mock(return_value=vector))).vector("query")

    def test_sentence_backend_is_cpu_and_offline_unless_opted_in(self):
        factory = Mock()
        module = SimpleNamespace(SentenceTransformer=factory)
        with patch.dict(sys.modules, sentence_transformers=module):
            for online in [False, True]:
                encoder = MiniLMEmbedder("local", online=online)
                factory.assert_called_with("local", device="cpu", trust_remote_code=False,
                                           local_files_only=not online)
                encoder.encode("query")
                factory.return_value.encode.assert_called_with(
                    "query", normalize_embeddings=True, show_progress_bar=False
                )
