"""CPU sentence encoders and a linear, per-profile candidate scan."""

from collections import Counter
from functools import lru_cache
import re
import unicodedata
from zlib import crc32

import numpy as np


def _canonical(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _unit(values):
    values = np.asarray(values, dtype=np.float32)
    norm = np.linalg.norm(values)
    if values.ndim != 1 or not np.isfinite(norm) or norm == 0:
        raise ValueError("Expected a finite nonzero vector")
    return values / norm


class HashingNgramEmbedder:
    """Deterministic lexical baseline. No training set or model files."""

    def __init__(self, dimensions=4096):
        if type(dimensions) is not int or dimensions < 1:
            raise ValueError("Expected a positive integer dimension")
        self.dimensions = dimensions

    def encode(self, text):
        words = re.findall(r"\w+", _canonical(text)) or [_canonical(text)]
        features = Counter()
        for word in words:
            features["w:" + word] += 2
            padded = "^" + word + "$"
            for size in (3, 4):
                features.update(padded[i:i + size] for i in range(len(padded) - size + 1))
        features.update(a + " " + b for a, b in zip(words, words[1:]))
        vector = np.zeros(self.dimensions, dtype=np.float32)
        for term, count in features.items():
            vector[crc32(term.encode("utf-8")) % self.dimensions] += count
        return _unit(vector)


class MiniLMEmbedder:
    """Load a local directory or cached model ID. Downloads require online=True."""

    def __init__(self, path="sentence-transformers/all-MiniLM-L6-v2", *,
                 online=False, backend="auto"):
        if backend not in {"auto", "sentence-transformers", "transformers"}:
            raise ValueError("Unknown MiniLM backend")
        options = dict(local_files_only=not online, trust_remote_code=False)
        if backend != "transformers":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                if backend != "auto":
                    raise
            else:
                self.tokenizer = None
                self.model = SentenceTransformer(str(path), device="cpu", **options)
                return

        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(path), **options)
        self.model = AutoModel.from_pretrained(
            str(path), use_safetensors=True, **options
        ).to("cpu").eval()

    def encode(self, text):
        if self.tokenizer is None:
            return self.model.encode(text, normalize_embeddings=True, show_progress_bar=False)

        import torch

        inputs = self.tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
        with torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            return _unit(pooled[0].numpy())


class Matcher:
    """Supply eligible rows in stable order. Only vectors are cached."""

    def __init__(self, embedder=None, match_threshold=0.60, core_near_threshold=0.49):
        if not 0 <= core_near_threshold <= match_threshold <= 1:
            raise ValueError("Expected 0 <= core_near_threshold <= match_threshold <= 1")
        self.match_threshold = match_threshold
        self.core_near_threshold = core_near_threshold
        self.embedder = embedder if embedder is not None else HashingNgramEmbedder()
        self.vector = lru_cache(maxsize=4096)(self._vector)

    def _vector(self, phrase):
        vector = _unit(self.embedder.encode(phrase))
        vector.setflags(write=False)
        return vector

    def clear_cache(self):
        self.vector.cache_clear()

    def similarity(self, a, b):
        return max(-1.0, min(1.0, float(self.vector(a) @ self.vector(b))))

    def _ranked(self, action, rows):
        """Sort by confidence, then regex, exact phrase, and input order."""
        query = self.vector(action)
        key = _canonical(action)
        scored = []
        for row in rows:
            phrases = (row["item"], *row.get("aliases", ()))
            lexical = bool(row.get("regex") and re.search(row["regex"], action, re.I))
            exact = any(_canonical(phrase) == key for phrase in phrases)
            score = max(float(query @ self.vector(phrase)) for phrase in phrases)
            score = 1.0 if lexical or exact else max(-1.0, min(1.0, score))
            scored.append((score, lexical, exact, row))
        return sorted(scored, key=lambda entry: entry[:3], reverse=True)

    def rank(self, action, rows):
        return [(s, row) for s, _, _, row in self._ranked(action, rows)]

    def match(self, action, rows):
        ranked = self._ranked(action, rows)
        if not ranked:
            return 0.0, None
        best, _, _, winner = ranked[0]
        for score, _, _, row in ranked:
            if score < self.match_threshold:
                break
            if row.get("scope") == "boundary" and not row.get("retired"):
                return score, row
        if winner.get("retired") or best < self.match_threshold:
            return best, None

        near_core = False
        seed = learned = None
        for score, lexical, exact, row in ranked:
            if row.get("retired"):
                continue
            if row["tier"] == "core":
                if score >= self.match_threshold:
                    return score, row
                near_core |= score >= self.core_near_threshold
            elif score >= self.match_threshold:
                if row.get("acquired"):
                    learned = learned or (score, row)
                elif seed is None:
                    seed = (score, row)

        if not near_core and (seed or learned):
            return seed or learned
        return best, None
