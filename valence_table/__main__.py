"""Run a lookup, paired checks or a warm scaling study."""
import argparse
import json
import os
from pathlib import Path

from . import Engine, MODES, MiniLMEmbedder
from .evaluation import Timer, benchmark, check

EXAMPLES = Path(__file__).resolve().parent / "examples"
if not EXAMPLES.is_dir():
    EXAMPLES = EXAMPLES.parent.parent / "examples"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("lookup")
    single.add_argument("profile")
    single.add_argument("action")
    single.add_argument("--context", type=json.loads, required=True)
    single.add_argument("--events", type=json.loads, default=[])
    single.add_argument("--mode", choices=MODES, default=MODES[0])
    single.add_argument("--db", default=":memory:")
    paired = commands.add_parser("check")
    paired.add_argument("--baseline")
    paired.add_argument("--details", action="store_true")
    scale = commands.add_parser("benchmark")
    scale.add_argument("--sizes", nargs="+", type=int, default=[47, 92, 182, 362])
    scale.add_argument("--repeat", type=int, default=4)
    for command in (single, paired, scale):
        command.add_argument("--table", default=EXAMPLES / "table.json")
        command.add_argument("--model-dir", type=Path, help="Offline CPU model directory")
        if command != single:
            command.add_argument("--probes", default=EXAMPLES / "probes.json")
    args = parser.parse_args()
    timer = Timer(watch=os.environ.get("VALENCE_WATCH") == "1")
    try:
        table = read(args.table)
        if args.model_dir and not args.model_dir.is_dir():
            parser.error("Expected a model directory")
        encoder = MiniLMEmbedder(args.model_dir) if args.model_dir else None
        if args.command == "lookup":
            with Engine(table, db=args.db, embedder=encoder) as engine:
                result = engine.lookup(args.profile, args.action, args.context,
                                       events=args.events, mode=args.mode)
        elif args.command == "check":
            baseline = read(args.baseline) if args.baseline else None
            result = check(table, read(args.probes), encoder, baseline=baseline,
                           timer=timer, details=args.details)
        else:
            result = benchmark(table, read(args.probes), args.sizes, args.repeat, encoder, timer=timer)
    except (ValueError, OSError, KeyError, ImportError) as exc:
        parser.error(str(exc))
    if timer.samples:
        result["direct"] = timer.summary()
        if timer.watch:
            result["samples"] = timer.samples
    print(json.dumps(result, allow_nan=False))
    return int(bool(result.get("failed")))


if __name__ == "__main__":
    raise SystemExit(main())
