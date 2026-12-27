"""Paired output checks and controlled, warm table expansion."""
from collections import defaultdict
import math
from statistics import median
import sys
from time import perf_counter_ns

from .engine import Engine

FIELDS = ("item", "valence", "note")


def stats(values):
    return dict(n=len(values), p50_ms=median(values),
                p95_ms=sorted(values)[math.ceil(.95 * len(values)) - 1])


class Timer:
    def __init__(self, watch=False):
        self.watch = watch
        self.samples = defaultdict(dict)

    def call(self, phase, key, operation, *args, **kwargs):
        if key in self.samples[phase]:
            raise ValueError("Duplicate timing key")
        if self.watch:
            print("@watch", "ready", phase, key, sep="\t", flush=True)
            if sys.stdin.readline() != "go\n":
                raise RuntimeError("Observer did not release worker")
        start = perf_counter_ns()
        result = operation(*args, **kwargs)
        elapsed = perf_counter_ns() - start
        if self.watch:
            print("@watch", "done", phase, key, sep="\t", flush=True)
        self.samples[phase][key] = elapsed / 1e6
        return result

    def summary(self):
        return {phase: stats(values.values()) for phase, values in self.samples.items()}


def check(table, probes, embedder=None, *, baseline=None, timer=None, details=False):
    if not probes:
        raise ValueError("No probes")
    timer = timer or Timer()
    pairs, failed, prior_failed = [], [], []
    with Engine(table, embedder=embedder) as current, Engine(
            table if baseline is None else baseline, embedder=embedder) as prior:
        for index, probe in enumerate(probes, 1):
            expected = probe["expected"]
            if not set(FIELDS) <= expected.keys() or type(expected["valence"]) is not int:
                raise ValueError(f"Incomplete expected output at {index}")
            inputs = {k: v for k, v in probe.items() if k != "expected"}
            key = str(index)
            after = timer.call("candidate", key, current.lookup, **inputs)
            before = timer.call("baseline", key, prior.lookup, base_only=baseline is None, **inputs)
            pair = {"index": index, "expected": expected}
            for label, result, failures in (("baseline", before, prior_failed),
                                             ("candidate", after, failed)):
                pair[label] = {k: result[k] for k in expected}
                if pair[label] != expected:
                    failures.append(index)
            if details or index in failed:
                pairs.append(pair)
        queue = current.journal.db.execute("SELECT COUNT(*) FROM preference_review_queue").fetchone()[0]
    return dict(total=len(probes), baseline_passed=len(probes)-len(prior_failed),
                candidate_passed=len(probes)-len(failed), failed=failed, review_rows=queue, pairs=pairs)


def benchmark(table, probes, sizes, repeat, embedder=None, *, timer=None):
    """Keep the workload fixed. Fail if padding changes decisions or evicts vectors."""
    timer = timer or Timer()
    if not sizes or list(sizes) != sorted(set(sizes)) or sizes[0] < len(table["rows"]) or repeat < 1:
        raise ValueError("Expected increasing sizes >= seed size and a positive repeat")
    queries = [(p["profile"], p["action"], dict(p["context"], offer_count=0, push_count=0))
               for p in probes if not p.get("events") and not p["context"].get("scene")]
    if not queries:
        raise ValueError("Need stateless probes")
    profiles = sorted({row["profile"] for row in table["rows"]})
    rows = list(table["rows"])
    runs = []
    reference = None
    for size in sizes:
        while len(rows) < size:
            i = len(rows)
            rows.append(dict(profile=profiles[i % len(profiles)], item=f"__control_{i:05d}",
                             category="control", note="Control", tier="mutable", valence=0))
        with Engine(dict(table, rows=rows), embedder=embedder) as engine:
            def decision(query):
                hit = engine.classify(*query, engine.seed)
                return tuple(hit[k] for k in FIELDS)

            if reference is None:
                seed = table["rows"]
                reference = []
                for q in queries:
                    hit = engine.classify(*q, seed)
                    reference.append(tuple(hit[k] for k in FIELDS))
            if [decision(q) for q in queries] != reference:
                raise RuntimeError("Padding changed answers")
            misses = engine.matcher.vector.cache_info().misses
            phase = f"rows-{size}"
            for n in range(repeat):
                for index, query in enumerate(queries):
                    hit = timer.call(phase, f"{n}/{index}", decision, query)
                    if hit != reference[index]:
                        raise RuntimeError("Unstable answer")
            if engine.matcher.vector.cache_info().misses != misses:
                raise RuntimeError("Vector cache too small for warm scan")
            runs.append(dict(rows=size, **stats(timer.samples[phase].values())))
    return dict(runs=runs, queries=len(queries), repeat=repeat, embedding_misses=0,
                p95_ratio=runs[-1]["p95_ms"] / runs[0]["p95_ms"])
