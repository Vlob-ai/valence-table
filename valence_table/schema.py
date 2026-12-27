"""Validate trusted, operator-authored tables before opening a journal."""
import math
import re


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def scalar(value):
    return text(value) or type(value) is bool or number(value)


def fields(obj, required, optional=()):
    require(isinstance(obj, dict) and set(required) <= obj.keys()
            and obj.keys() <= set(required) | set(optional),
            f"Expected fields {required} and optional {optional}")


def outcome(obj):
    require(type(obj["valence"]) is int and -3 <= obj["valence"] <= 3,
            "Expected integer valence in -3..3")
    require(text(obj["note"]), "Expected a nonempty note")


def validate(table):
    fields(table, ("relationships", "rows"), ("match_threshold", "core_near_threshold"))
    match = table.get("match_threshold", .60)
    near = table.get("core_near_threshold", .49)
    require(number(match) and number(near) and 0 <= near <= match <= 1, "Invalid thresholds")
    policies = table["relationships"]
    require(isinstance(policies, dict) and policies, "Missing relationship policies")
    for name, policy in policies.items():
        require(text(name), "Invalid relationship")
        fields(policy, (), ("grace", "grace_note", "premium", "premium_note",
                            "unacquainted", "ceiling", "note"))
        for key in ("grace", "unacquainted"):
            require(type(policy.get(key, False)) is bool, f"Expected boolean {key}")
        for key in ("premium", "ceiling"):
            value = policy.get(key, 0)
            require(type(value) is int and 0 <= value <= 3, f"Expected {key} in 0..3")
        for key in ("note", "grace_note", "premium_note"):
            require(key not in policy or text(policy[key]), f"Invalid {key}")
        if policy.get("premium") or policy.get("unacquainted"):
            require("premium_note" in policy, "Missing recognition guidance")
        if policy.get("grace"):
            require("grace_note" in policy, "Missing grace guidance")

    require(isinstance(table["rows"], list) and table["rows"], "Missing rows")
    seen = set()
    for row in table["rows"]:
        fields(row, ("profile", "item", "category", "tier", "valence", "note"),
               ("version", "aliases", "scope", "conditionals", "regex", "grace",
                "recognition", "retired", "acquired"))
        outcome(row)
        require(all(text(row[k]) for k in ("profile", "item", "category")), "Invalid row key")
        key = row["profile"], row["item"].strip().casefold()
        require(key not in seen, f"Duplicate row {key}")
        seen.add(key)
        require(row["tier"] in ("core", "mutable"), "Unknown tier")
        scope = row.get("scope", "general")
        require(scope in ("general", "boundary", "contact"), "Unknown scope")
        require(scope != "boundary" or row["tier"] == "core", "Boundaries require core")
        require(not row.get("acquired") or row["tier"] == "mutable", "Invalid learned tier")
        require(type(row.get("version", 1)) is int and row.get("version", 1) >= 1,
                "Invalid version")
        for name in ("recognition", "retired", "acquired", "grace"):
            require(type(row.get(name, False)) is bool, f"Invalid {name}")
        if "regex" in row:
            require(text(row["regex"]), "Invalid regex")
            try:
                re.compile(row["regex"], re.I)
            except re.error as exc:
                raise ValueError(f"Invalid regex for {key}") from exc
        aliases = row.get("aliases", [])
        require(isinstance(aliases, list) and all(map(text, aliases)), "Invalid aliases")
        branches = row.get("conditionals", [])
        require(isinstance(branches, list), "Expected ordered branch list")
        if scope == "boundary":
            require(row["valence"] == -3 and not branches,
                    "A hard boundary must be an unconditional -3")
        for branch in branches:
            fields(branch, ("when", "valence", "note"))
            outcome(branch)
            when = branch["when"]
            require(isinstance(when, dict) and when and all(map(text, when)), "Invalid condition")
            for value in when.values():
                if isinstance(value, dict):
                    require(value and value.keys() <= {"lt", "gte"}
                            and all(map(number, value.values())), "Invalid range")
                elif isinstance(value, list):
                    require(value and all(map(scalar, value)), "Invalid membership")
                else:
                    require(scalar(value), "Invalid predicate")
    return table
