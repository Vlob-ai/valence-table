"""Run with python -m examples.lifecycle from the repository root."""

import json
from pathlib import Path

from valence_table import Engine


def run():
    table = json.loads(Path(__file__).with_name("table.json").read_text(encoding="utf-8"))
    engine = Engine(table)
    action = "project a lattice over seabed tiles"
    notes = {
        1: "Offer a trial of the lattice view.",
        2: "Recommend the lattice view for comparing neighboring tiles.",
    }

    def lookup(survey):
        return engine.lookup("soundings_officer", action, {
            "relationship": "station_crew", "survey": survey,
        }, mode="api-without-prefill")

    def review(batch, ratings):
        # Each rating comes from a separate simulated survey debrief.
        for index, rating in enumerate(ratings, 1):
            sample = lookup(f"{batch}-{index}")
            engine.journal.observe(sample["interaction"], rating)
        change, = engine.grow(category="survey", notes=notes)
        return change

    try:
        acquired = review("estuary", [2, 1, 2])
        queued = engine.journal.db.execute(
            "SELECT COUNT(*) FROM preference_review_queue"
        ).fetchone()[0]
        trial = lookup("trial")
        shifted = review("inlet", [3, 2, 3])
        recommended = lookup("recommendation")
        retired = review("shoal", [-2, -1, -2, -1, -2])
        masked = lookup("retirement check")
        restored = engine.rollback(retired["id"])
        final = lookup("rollback check")
        return {
            "action": action,
            "initial_review_count": queued,
            "changes": [acquired, shifted, retired, restored],
            "trial_valence": trial["valence"],
            "recommended_valence": recommended["valence"],
            "retired_item": masked["item"],
            "retired_review_required": masked["review_required"],
            "restored_item": final["item"],
            "restored_valence": final["valence"],
        }
    finally:
        engine.close()


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
