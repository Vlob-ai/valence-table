# valence-table

Ranked choice, posture selection and response shaping over a structured valence table. Each lookup returns the selected item, a signed response level and a concrete instruction for what to do next. Applications range from operational risk assessment, compliance triage and safety escalation to interactive agents and roleplay.

In the fictional harbor simulation, a watch partner who stages the exact sonar preset earns **+2** and a thank-you. A liaison earns **+1**. An unverified caller earns **−1** and a request for credentials and the source of the preset. The same three actors all receive **−3** for removing a winch lockout tag.

## Run from the checkout

Python 3.11+ and NumPy are sufficient for the default hashing encoder. No model download, service or GPU is needed.

```sh
python -m pip install .
python -B -m unittest discover
python -B -m valence_table check
python -B -m examples.lifecycle
python -B observer.py check
python -B observer.py benchmark --sizes 47 92 182 362
```

```python
import json
from pathlib import Path
from valence_table import Engine

table = json.loads(Path("examples/table.json").read_text(encoding="utf-8"))
with Engine(table) as engine:
    result = engine.lookup(
        "soundings_officer", "stage the exact sonar preset",
        {"relationship": "unverified_caller", "anticipated": True},
        mode="local-with-prefill",
    )
    print(result["valence"], result["note"])
```

The output is `-1 Ask how the caller obtained the private preset and request credentials.`

For CPU MiniLM, install `python -m pip install ".[minilm]"` or `".[sentences]"` and run `python -m valence_table check --model-dir PATH`. All CLI model loads use a local directory. In Python, pass `embedder=MiniLMEmbedder(path)` to `Engine`. The optional Sentence Transformers backend takes precedence when installed. The Transformers fallback uses masked mean pooling and normalization. To explicitly allow a model download, call `MiniLMEmbedder(online=True)` in an environment with network access.

## Author a table

Start from [the 33-row example](examples/table.json) and [102 paired probes](examples/probes.json). The channel pilot, soundings officer and incident registrar each have ten main rows and one routine-contact supplement. Six relationship policies cover a watch partner, station crew, liaison officer, visiting operator, vendor representative and unverified caller. The policies and actions are fictional simulation inputs. Keep consequential decisions under independent human and system controls.

```sh
python -m valence_table check --table examples/table.json --probes examples/probes.json --details
python -m valence_table lookup channel_pilot "request the reserve tug" --context '{"relationship":"station_crew","scene":"flood","actor":"launch","request":"tug"}' --events '[{"id":"slot-1","act":"offer"}]' --db trial.sqlite
```

The shell examples use POSIX quoting. Use a separate database per table. Without `--db` the database lives in memory for one invocation. Treat the table, regular expressions, private guidance and context facts as trusted operator input. The journal stores action text and context in plaintext.

| Field | Contract |
| --- | --- |
| `relationships` | Map a class name to a policy object. An empty object means no adjustments. Each lookup supplies a class in `context.relationship`. |
| `rows` | Array keyed by unique `(profile, item)`. Required fields are `profile`, `item`, `category`, `tier`, `valence`, `note`. |
| `valence` | Integer from −3 (hard rejection or critical alarm) through 0 (neutral or routine) to +3 (strong endorsement or delight). |
| `tier` | `core` is protected from learning. `mutable` permits observed changes. Version starts at 1. |
| `scope` | `general` by default. `contact` supplements only classes marked `unacquainted`. A `boundary` is an unconditional core −3. |
| `aliases`, `regex` | Optional alternate phrases and a case-insensitive lexical disambiguator. See amber and adrift buoy reports. |
| `conditionals` | Ordered array of objects containing `when`, `valence` and `note`. First matching branch replaces both base fields. All predicates must hold. |
| `when` | Scalar equality, membership in a list, or numeric bounds such as `{"gte": 2, "lt": 6}`. A scalar also matches membership in a list of observed facts. Missing facts fail. |

### Selection and relationship policy

1. Filter by profile and scope. Score each row by the highest embedding cosine over its item and aliases. Exact phrases and matching regular expressions receive 1. Ties favor regex, exact spelling, then table order. The default encoder hashes word and character n-grams. Tune thresholds on held-out phrases separately for each encoder.
2. Give qualifying hard boundaries priority over competing matches. Otherwise a retired winner masks fallback. A qualifying core hit precedes mutable rows. With no core hit, a nearby core at or above `core_near_threshold` blocks mutable and learned matches. Authored mutable rows precede acquired ones. Defaults are 0.60 for `match_threshold` and 0.49 for the near guard. The example uses 0.82 and 0.73.
3. Evaluate branches. Fog takes priority over load and shift-hour checks. For disclosure the registrar distinguishes public recognition (0), unentrusted speculation (−1), an accidental leak of entrusted information (−2) and deliberate betrayal (−3). Supply `entrusted`, `disclosed` and `deliberate` explicitly.
4. A selected −3 is final. On other rows, matching row and policy `grace` flags lift a mild −1 to 0 and append `grace_note`. For a nonnegative `recognition` row with `anticipated: true`, a known class can add a `premium` and replace the note with `premium_note`. An unacquainted actor gets −1 and an inquiry instead. Finally apply the class `ceiling` and append its optional context `note`. The visiting operator caps approval at +1 and the vendor at 0.

### Two independent escalation ladders

Supply distinct ordered events with string `id` and `act`. History is scoped to the profile and `(scene, actor, request)`. Replayed IDs are idempotent. Conflicting replays fail. Cache hits never advance the scene. Direct counter inputs are rejected.

| Observed events | Derived fact and example response |
| --- | --- |
| Five `offer` events | `offer_count` takes the reserve tug from +1 to 0, −1, −2, −3. |
| `deflect`, four `push` events, `respect` | `push_count` advances only after deflection. Restricted replay requests score 0, −1, −1, −2, −3, then 0. The two −1 steps have different instructions. Respect resets persistence. |

### Response shaping and the smart lever

Put `cue` in private system or developer context. Intensity alone can produce a wary reply that omits the actual credential question. On backends supporting a private assistant prefill, place `prefill` at the start of the assistant's private planning channel. This commits the opening to the resolved level and the specific action. Keep both fields out of public dialogue. Test actual generated replies separately for execution of that action. This package assembles guidance and runs no generator.

| Mode | Mapped response | Unmapped response |
| --- | --- | --- |
| `local-with-prefill` | Cue and assistant commitment | Cache miss |
| `api-without-prefill` | Cue | Cache and flag for review |
| `local-without-prefill` | Cue on degraded local path | Cache and flag for review |

An unverified caller asking for published hours gets a named routine item, 0 and a courteous protocol note. A miss returns `item=None`, 0, an empty note and no guidance. SQLite retains both. Query `SELECT * FROM interactions WHERE item IS NULL` for misses or `SELECT * FROM preference_review_queue` for flagged events grouped by interaction and mode.

### Observed growth and rollback

[Run the lifecycle](examples/lifecycle.py) to simulate independent survey debriefs. Attach an external rating with `engine.journal.observe(result["interaction"], rating)`. Repeated identical lookups share one interaction. Record independent occasions with distinct factual context. Never feed the prediction back as an observation.

`engine.grow(category, notes)` accepts a category and a mapping from signed levels to guidance. Three consecutive independent observations in one direction move a general mutable row by one level or acquire an uncovered cluster at ±1. Unknown phrases cluster at cosine 0.76 against the first phrase. Existing matches and nearby core rows block acquisition. Five consecutive opposite ratings retire a row, even across a drift review. The append-only `changes` journal stores versions, evidence IDs and before/after snapshots. `engine.rollback(change_id)` appends a compensating revision for a current change. Reverting acquisition leaves a retired mask.

## Verification and measurement

`check` compares the same ordered probes on two independent journals. The default baseline uses only the selected row's base value and note. Use `--baseline FILE` for a second fully resolved table. Grading requires the exact item, signed valence and entire note, plus any additional expected fields. A candidate miss exits nonzero. The example includes controlled phrases, aliases, lexical and fuzzy matches, explicit event histories and null controls.

The harbor fixture scores **102/102** against **63/102** for the base-value control with either the hashing encoder or CPU all-MiniLM-L6-v2. Seven probes return null. Five API misses and one degraded local miss enter the review queue. The remaining miss uses the prefill-capable path.

`benchmark` fixes the stateless workload, distributes synthetic distractors across profiles and warms all vectors before timing in-memory decisions. It fails on an answer change or embedding cache miss. Use increasing `--sizes` at least as large as the seed and `--repeat N` for more passes. Paired checks include journaling, while the warm benchmark excludes it.

`observer.py` starts a worker with dedicated pipes. Each `@watch` ready/done frame carries only phase and request ID. The parent clocks release through completion. The worker separately clocks the call and reports durations after the run. Missing or duplicate keys fail. `python observer.py --raw check` retains both streams. The gap is observer median minus direct median, including pipe and scheduling costs. No correction is applied. Optional `.[monitoring]` adds system CPU and RAM samples. `--gpu` before the command requests GPU 0 sampling if the external utility is available. The classifier always runs on CPU.

### Historical Phase Two method measurements

A separate single-machine, sequential CPU study with all-MiniLM-L6-v2 scored **400/400** paired checks versus **361/400** for its prior resolver. These are historical method results from a different table and baseline. The original corpus is outside this release. Grading covered classifier outputs only. Fresh wording measured latency without a correctness grade.

| Suite | Fresh median, direct / observer (ms) | Warm cached median, direct / observer (ms) |
| --- | ---: | ---: |
| 74 | 6.001 / 6.093 | 0.103 / 0.124 |
| 400 | 6.125 / 6.216 | 0.091 / 0.110 |

The median clock gaps were about 0.02–0.09 ms. The first lookup took roughly 4.5–4.8 seconds including initialization. The controlled expansion repeated 195 fixed cases 16 times per size, with unchanged answers and zero vector misses.

| Rows | 47 | 92 | 182 | 362 |
| --- | ---: | ---: | ---: | ---: |
| Direct warm p95 (ms) | 0.221 | 0.315 | 0.487 | 0.831 |

Warm p95 stayed under one millisecond and increased **3.76×**. Candidate scoring scans each subject's phrases linearly, then ranks the rows. These observations give no concurrency or large-table latency guarantee.

## Release checks

Run `python -B scripts/audit_identifiers.py --denylist-file PATH` in a clean checkout with a UTF-8 file outside the repository, one forbidden identifier per line. Use `-` for stdin. The audit scans working files including ignored files, paths, all branch and tag Git patches and historical blobs. It rejects binary files, local paths, email addresses and common secret formats. Only the designated public no-reply identity is exempt in commit metadata. Keep environments, databases and generated files outside the release tree.

[MIT License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
