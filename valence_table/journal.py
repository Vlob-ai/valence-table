"""SQLite interaction cache, observed scene history and mutable table revisions."""

from collections import defaultdict
from contextlib import contextmanager
import json
import sqlite3


MODES = ("local-with-prefill", "api-without-prefill", "local-without-prefill")

_SCHEMA = """
PRAGMA foreign_keys=ON;
PRAGMA recursive_triggers=ON;
CREATE TABLE IF NOT EXISTS scene_events (
    seq INTEGER PRIMARY KEY, profile TEXT, scene TEXT, actor TEXT, request TEXT,
    event_id TEXT, act TEXT, UNIQUE(profile, scene, actor, request, event_id)
);
CREATE TABLE IF NOT EXISTS interactions (
    id INTEGER PRIMARY KEY, profile TEXT, action TEXT, context TEXT,
    item TEXT, version INTEGER, branch INTEGER, valence INTEGER, snapshot TEXT,
    observed INTEGER CHECK(observed BETWEEN -3 AND 3),
    UNIQUE(profile, action, context, snapshot)
);
CREATE VIEW IF NOT EXISTS misses AS SELECT * FROM interactions WHERE item IS NULL;
CREATE TABLE IF NOT EXISTS preference_events (
    id INTEGER PRIMARY KEY, interaction INTEGER REFERENCES interactions,
    timestamp TEXT DEFAULT CURRENT_TIMESTAMP, mode TEXT, score REAL, review_required INTEGER
);
CREATE VIEW IF NOT EXISTS preference_review_queue AS
    SELECT i.id AS interaction, i.profile, i.action, i.context, e.mode,
           MIN(e.id) AS event_id, COUNT(*) AS occurrences, MAX(e.timestamp) AS last_seen
    FROM preference_events e JOIN interactions i ON i.id=e.interaction
    WHERE e.review_required=1 GROUP BY i.id, e.mode;
CREATE TABLE IF NOT EXISTS changes (
    id INTEGER PRIMARY KEY, profile TEXT, item TEXT, version INTEGER, kind TEXT,
    timestamp TEXT DEFAULT CURRENT_TIMESTAMP, before_json TEXT, after_json TEXT,
    evidence TEXT, opposition TEXT, UNIQUE(profile, item, version)
);
CREATE TRIGGER IF NOT EXISTS no_change_update BEFORE UPDATE ON changes
    BEGIN SELECT RAISE(ABORT, 'Append only'); END;
CREATE TRIGGER IF NOT EXISTS no_change_delete BEFORE DELETE ON changes
    BEGIN SELECT RAISE(ABORT, 'Append only'); END;
CREATE TABLE IF NOT EXISTS consumed (
    interaction INTEGER PRIMARY KEY REFERENCES interactions,
    change_id INTEGER REFERENCES changes
);
"""


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _text(value):
    return isinstance(value, str) and bool(value.strip())


class Journal:
    """Use one database per table. Close the connection when done."""

    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)

    def close(self):
        self.db.close()

    @contextmanager
    def transaction(self):
        """Commit scene changes and their decision together, or discard both."""
        if self.db.in_transaction:
            yield self.db
        else:
            with self.db as db:
                db.execute("BEGIN IMMEDIATE")
                yield db

    def counts(self, profile, scene, actor, request, events=()):
        """Atomically append explicit events and replay only this request's history."""
        key = (profile, scene, actor, request)
        if not all(map(_text, key)):
            raise ValueError("Missing event scope")
        with self.transaction() as db:
            for event in events:
                if (not isinstance(event, dict) or set(event) != {"id", "act"}
                        or not _text(event["id"])
                        or event["act"] not in ("offer", "deflect", "push", "respect")):
                    raise ValueError("Invalid scene event")
                identity = (*key, event["id"])
                db.execute("""INSERT INTO scene_events(profile,scene,actor,request,event_id,act)
                              VALUES(?,?,?,?,?,?) ON CONFLICT DO NOTHING""", (*identity, event["act"]))
                stored = db.execute("""SELECT act FROM scene_events WHERE profile=? AND scene=?
                                       AND actor=? AND request=? AND event_id=?""", identity).fetchone()
                if stored[0] != event["act"]:
                    raise ValueError("Conflicting event replay")
            offers = pushes = 0
            active = False
            for (act,) in db.execute("""SELECT act FROM scene_events WHERE profile=? AND scene=?
                                        AND actor=? AND request=? ORDER BY seq""", key):
                if act == "offer":
                    offers += 1
                elif act == "deflect":
                    active = True
                elif act == "respect":
                    active, pushes = False, 0
                elif active:
                    pushes += 1
            return {"offer_count": offers, "push_count": pushes}

    def record(self, profile, action, context, result, mode):
        """Cache one decision per input and resolution, logging each path separately."""
        if mode not in MODES:
            raise ValueError("Unknown path mode")
        snapshot = _json({k: result.get(k) for k in ("item", "version", "branch", "valence", "note")})
        key = (profile, action, _json(context), snapshot)
        review = result["item"] is None and mode != "local-with-prefill"
        with self.transaction() as db:
            db.execute("""INSERT INTO interactions(profile,action,context,snapshot,item,version,branch,valence)
                          VALUES(?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING""",
                       (*key, result["item"], result.get("version"), result.get("branch"), result["valence"]))
            ident = db.execute("""SELECT id FROM interactions WHERE profile=? AND action=?
                                  AND context=? AND snapshot=?""", key).fetchone()[0]
            event = db.execute("""INSERT INTO preference_events(interaction,mode,score,review_required)
                                  VALUES(?,?,?,?)""", (ident, mode, result.get("score"), review))
            return dict(interaction=ident, event_id=event.lastrowid, review_required=review)

    def observe(self, interaction, observed):
        """Attach one independent measurement to the interaction, allowing identical retries."""
        if type(interaction) is not int or interaction <= 0:
            raise ValueError("Expected a positive interaction ID")
        if type(observed) is not int or not -3 <= observed <= 3:
            raise ValueError("Observation must be an integer in [-3, 3]")
        with self.db as db:
            if not db.execute("""UPDATE interactions SET observed=? WHERE id=?
                                 AND (observed IS NULL OR observed=?)""",
                              (observed, interaction, observed)).rowcount:
                raise ValueError("Missing interaction or conflicting observation")

    def rows(self, seed_rows):
        """Replay against the supplied seed, detecting edits beneath mutable revisions."""
        index = {(r["profile"], r["item"]): r for r in seed_rows}
        for event in self.db.execute("SELECT * FROM changes ORDER BY id"):
            key = event["profile"], event["item"]
            current = index.get(key)
            if current and current["tier"] == "core":
                continue
            if current != json.loads(event["before_json"]):
                raise ValueError(f"Reconcile changed seed for {key}")
            index[key] = json.loads(event["after_json"])
        return list(index.values())

    def _append(self, before, after, kind, evidence, opposition=None):
        if any(r and r["tier"] != "mutable" for r in (before, after)):
            raise ValueError("Core rows are immutable")
        version = before.get("version", 1) + 1 if before else 1
        after = dict(after, version=version)
        key = after["profile"], after["item"]
        cursor = self.db.execute("""INSERT INTO changes
                                    (profile,item,version,kind,before_json,after_json,evidence,opposition)
                                    VALUES(?,?,?,?,?,?,?,?)""",
                                 (*key, version, kind, _json(before), _json(after),
                                  _json(evidence), _json(opposition)))
        return dict(id=cursor.lastrowid, profile=key[0], item=key[1], version=version,
                    kind=kind, evidence=evidence)

    def rollback(self, change_id, seed_rows):
        """Revert the current version by appending a compensating change."""
        if type(change_id) is not int or change_id <= 0:
            raise ValueError("Expected a positive change ID")
        with self.db as db:
            db.execute("BEGIN IMMEDIATE")
            change = db.execute("SELECT * FROM changes WHERE id=?", (change_id,)).fetchone()
            if not change:
                raise ValueError("Unknown change")
            current = json.loads(change["after_json"])
            if current not in self.rows(seed_rows):
                raise ValueError("Only the current revision may be reverted")
            previous = json.loads(change["before_json"]) or dict(current, retired=True)
            return self._append(current, previous, "rollback", json.loads(change["evidence"]))

    def _groups(self, matcher, cluster_threshold):
        known, misses = defaultdict(list), defaultdict(list)
        for event in self.db.execute("""SELECT * FROM interactions WHERE observed IS NOT NULL
                                        AND id NOT IN (SELECT interaction FROM consumed) ORDER BY id"""):
            profile = event["profile"]
            if event["item"] is not None:
                known[profile, event["item"]].append(event)
                continue
            for cluster in misses[profile]:
                if matcher.similarity(cluster[0]["action"], event["action"]) >= cluster_threshold:
                    cluster.append(event)
                    break
            else:
                misses[profile].append([event])
        for (profile, item), events in known.items():
            yield profile, item, events
        for profile, clusters in misses.items():
            for events in clusters:
                yield profile, None, events

    @staticmethod
    def _covered(matcher, profile, rows, actions):
        candidates = [r for r in rows if r["profile"] == profile]
        for action in actions:
            for score, row in matcher.rank(action, candidates):
                if score >= matcher.match_threshold:
                    return True
                if row["tier"] == "core" and score >= matcher.core_near_threshold:
                    return True
        return False

    @staticmethod
    def _streak(events, base, version):
        """Walk backwards until agreement, a reversal or a contextual exception."""
        streak = []
        for event in reversed(events):
            delta = event["observed"] - base
            if (event["branch"] is not None or event["valence"] != base
                    or event["version"] != version or not delta
                    or (streak and delta * (streak[0]["observed"] - base) < 0)):
                break
            streak.append(event)
        return streak

    def _opposition(self, row, events):
        """Only retirement can span drift revisions. A rollback starts a new run."""
        version = row.get("version", 1)
        last = self.db.execute("""SELECT opposition FROM changes WHERE profile=? AND item=?
                                  AND version=? AND kind='drift'""",
                               (row["profile"], row["item"], version)).fetchone()
        carry = json.loads(last[0]) if last else None
        base = row["valence"]
        anchor = carry["anchor"] if carry else base
        ids = carry["ids"] if carry else []
        for event in events:
            if (event["branch"] is not None or event["valence"] != base
                    or event["version"] != version or event["observed"] * anchor >= 0):
                ids, anchor = [], base
            else:
                ids.append(event["id"])
        return {"anchor": anchor, "ids": ids} if ids else None

    def grow(self, seed_rows, *, matcher, category, notes, cluster_threshold=0.76):
        """Review a batch, applying at most one step per row and consuming superseded data."""
        if not 0 < cluster_threshold <= 1:
            raise ValueError("Expected 0 < cluster_threshold <= 1")
        with self.db as db:
            db.execute("BEGIN IMMEDIATE")
            rows = self.rows(seed_rows)
            index = {(r["profile"], r["item"]): r for r in rows}
            changes = []
            for profile, item, events in self._groups(matcher, cluster_threshold):
                row = index.get((profile, item))
                if item is not None and (not row or row["tier"] != "mutable" or row.get("retired")
                                         or row.get("scope", "general") != "general"):
                    continue
                base = row["valence"] if row else 0
                version = row.get("version", 1) if row else None
                tail = self._streak(events, base, version)
                opposition = self._opposition(row, events) if row else None
                if opposition and len(opposition["ids"]) >= 5:
                    kind, new = "retire", dict(row, retired=True)
                    evidence = opposition["ids"]
                    opposition = None
                elif len(tail) < 3:
                    continue
                else:
                    evidence = [e["id"] for e in reversed(tail)]
                    value = base + (1 if tail[0]["observed"] > base else -1)
                    kind = "drift" if row else "acquire"
                    initial = row
                    if not initial:
                        actions = list(dict.fromkeys(e["action"] for e in reversed(tail)))
                        if self._covered(matcher, profile, rows, actions):
                            continue
                        initial = dict(profile=profile, item=actions[0], aliases=actions[1:],
                                       tier="mutable", category=category, acquired=True, scope="general")
                    new = dict(initial, valence=value, note=notes.get(value, notes.get(str(value))))
                    if not _text(new["note"]) or not _text(new["category"]):
                        raise ValueError("Missing guidance or category")
                change = self._append(row, new, kind, evidence, opposition)
                db.executemany("INSERT INTO consumed VALUES (?,?)", [(e["id"], change["id"]) for e in events])
                changes.append(change)
                if not row:
                    rows.append(new)
            return changes
