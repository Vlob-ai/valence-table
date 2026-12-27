"""Time a worker from a separate process. Control frames carry only event keys."""
import argparse
from collections import defaultdict
import json
import os
import shutil
import subprocess
import sys
import threading
from time import perf_counter_ns

from valence_table.evaluation import stats


def sample(stop, gpu, samples):
    try:
        import psutil
    except ImportError:
        psutil = None
    helper = shutil.which("nvidia-smi") if gpu else None
    while not stop.is_set():
        point = {}
        if psutil:
            point["ram_available"] = psutil.virtual_memory().available
            cpu = psutil.cpu_percent()
            if samples:
                point["cpu_percent"] = cpu
        if helper:
            try:
                raw = subprocess.check_output(
                    [helper, "-i", "0", "--query-gpu=utilization.gpu,memory.used",
                     "--format=csv,noheader,nounits"], timeout=2, text=True, stderr=subprocess.DEVNULL)
                point["gpu_percent"], point["gpu_mib"] = map(float, raw.split(","))
            except (OSError, subprocess.SubprocessError, ValueError):
                helper = None
        if point:
            samples.append(point)
        stop.wait(1)


def compare(direct, external):
    if not direct or direct.keys() != external.keys():
        raise ValueError("Unpaired phases")
    summary = {}
    for phase, worker in direct.items():
        parent = external[phase]
        if not worker or worker.keys() != parent.keys():
            raise ValueError("Unpaired requests")
        a, b = stats(worker.values()), stats(parent.values())
        summary[phase] = dict(direct=a, observer=b, median_gap_ms=b["p50_ms"] - a["p50_ms"])
    return summary


def listen(proc):
    external = defaultdict(dict)
    active = None
    report = None
    for line in proc.stdout:
        received = perf_counter_ns()
        if not line.startswith("@watch\t"):
            if active or report is not None:
                raise ValueError("Unexpected worker output")
            report = json.loads(line)
            continue
        _, event, phase, key = line.rstrip("\r\n").split("\t")
        if event == "ready" and not active and key not in external[phase] and report is None:
            active = (phase, key)
            start = perf_counter_ns()
            proc.stdin.write("go\n")
            proc.stdin.flush()
        elif event == "done" and active == (phase, key):
            external[phase][key] = (received - start) / 1e6
            active = None
        else:
            raise ValueError("Invalid or duplicate handshake")
    if active or report is None:
        raise ValueError("Incomplete worker run")
    return report, external


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="Sample GPU 0 if available")
    parser.add_argument("--raw", action="store_true", help="Include paired request durations")
    parser.add_argument("command", choices=["check", "benchmark"])
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    stop, samples = threading.Event(), []
    monitor = threading.Thread(target=sample, args=(stop, args.gpu, samples))
    monitor.start()
    try:
        cmd = [sys.executable, "-B", "-m", "valence_table", args.command, *args.options]
        with subprocess.Popen(cmd, env=dict(os.environ, VALENCE_WATCH="1"),
                              stdout=subprocess.PIPE, stdin=subprocess.PIPE, text=True) as proc:
            try:
                report, external = listen(proc)
            except BaseException:
                proc.kill()
                raise
    finally:
        stop.set()
        monitor.join()
    direct = report.pop("samples")
    report["clocks"] = compare(direct, external)
    report["system_samples"] = samples
    if args.raw:
        report["durations_ms"] = {"worker": direct, "observer": external}
    print(json.dumps(report))
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
