"""Separate semantic selection, contextual judgment and durable observations."""
from copy import deepcopy

from .journal import Journal, MODES
from .matcher import Matcher
from .schema import number, require, text, validate


def satisfies(actual, expected):
    if isinstance(expected, dict):
        return number(actual) and all(
            actual < n if op == "lt" else actual >= n for op, n in expected.items()
        )
    if isinstance(expected, list):
        return any(satisfies(actual, choice) for choice in expected)
    if isinstance(actual, (tuple, list, set)):
        return any(satisfies(v, expected) for v in actual)
    return (type(actual) is type(expected) or number(actual) and number(expected)) and actual == expected


def resolve(row, facts, policy, *, base_only=False):
    chosen, branch = row, None
    if not base_only:
        for i, option in enumerate(row.get("conditionals", ())):
            if all(satisfies(facts.get(k), v) for k, v in option["when"].items()):
                chosen, branch = option, i
                break
    value, note = chosen["valence"], chosen["note"]
    if not base_only and row.get("scope") != "boundary" and value != -3:
        if value == -1 and row.get("grace") and policy.get("grace"):
            value, note = 0, note + " " + policy["grace_note"]
        if value >= 0 and row.get("recognition") and facts.get("anticipated") is True:
            if policy.get("unacquainted"):
                value, note = -1, policy["premium_note"]
            elif policy.get("premium"):
                value, note = min(3, value + policy["premium"]), policy["premium_note"]
        value = min(value, policy.get("ceiling", 3))
        if policy.get("note"):
            note += " " + policy["note"]
    return dict(item=row["item"], tier=row["tier"], version=row.get("version", 1),
                branch=branch, valence=value, note=note)


def shape(result):
    """Return private guidance and an optional private assistant commitment."""
    if result["item"] is None:
        return {"cue": "", "prefill": None}
    level = f"{result['valence']:+d}"
    cue = (f"Private guidance. Intensity {level} on a scale from -3 to +3. "
           f"{result['note']} Carry out the guidance in your own words. Keep the scale private.")
    prefill = None
    if result["mode"] == MODES[0]:
        prefill = f"My response plan ({level})\n{result['note']}\n"
    return dict(cue=cue, prefill=prefill)


class Engine:
    def __init__(self, table, *, db=":memory:", embedder=None):
        self.table = deepcopy(validate(table))
        self.seed = self.table["rows"]
        self.profiles = {r["profile"] for r in self.seed}
        self.matcher = Matcher(embedder, table.get("match_threshold", .6),
                               table.get("core_near_threshold", .49))
        self.journal = Journal(db)

    def close(self):
        self.journal.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def classify(self, profile, action, facts, rows, *, base_only=False):
        """Pure classification on a snapshot with already derived facts."""
        policy = self.table["relationships"][facts["relationship"]]
        candidates = [r for r in rows if r["profile"] == profile and
                      (r.get("scope") != "contact" or policy.get("unacquainted"))]
        score, row = self.matcher.match(action, candidates)
        if row is None:
            return dict(item=None, tier=None, branch=None, version=None, valence=0, note="", score=score)
        return dict(resolve(row, facts, policy, base_only=base_only), score=score)

    def lookup(self, profile, action, context, *, events=(), mode=MODES[0], base_only=False):
        require(text(profile) and profile in self.profiles, "Unknown profile")
        require(text(action) and mode in MODES, "Invalid action or path mode")
        require(isinstance(context, dict) and text(context.get("relationship"))
                and context["relationship"] in self.table["relationships"], "Unknown relationship")
        require(not {"offer_count", "push_count", "pushes_after_deflection"} & context.keys(),
                "Supply observed events instead of counters")
        require(isinstance(events, (list, tuple)), "Expected an event sequence")
        keys = [context.get(k) for k in ("scene", "actor", "request")]
        counts = dict(offer_count=0, push_count=0)
        with self.journal.transaction():
            rows = self.journal.rows(self.seed)
            if events or all(map(text, keys)):
                require(all(map(text, keys)), "Events require scene, actor and request")
                counts = self.journal.counts(profile, *keys, events)
            facts = dict(context, **counts)
            result = self.classify(profile, action, facts, rows, base_only=base_only)
            result.update(self.journal.record(profile, action, facts, result, mode))
        result.update(mode=mode, **counts)
        result.update(shape(result))
        return result

    def grow(self, category, notes):
        return self.journal.grow(self.seed, matcher=self.matcher, category=category, notes=notes)

    def rollback(self, change_id):
        return self.journal.rollback(change_id, self.seed)
