"""Collect isolated routed kernels with msprof and preserve task PMU and LP sensor data."""

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

from .plan import CORES, STAGES, Plan


def labels(config):
    # The same one-kernel precision check precedes timing and follows each block.
    for stage in STAGES[::-1] if config["reverse"] else STAGES:
        yield stage, "check", -1
        for phase in (["continuous", "spaced"] if config["gap_us"] else ["continuous"]):
            for step in range(-config["warmup"], config["loops"]):
                for _ in range(config["batch"]):
                    yield stage, phase, step
            yield stage, "check", -1


def decode(tasks, config):
    keys = ("aic_mac_ratio", "aic_scalar_ratio", "aic_mte1_ratio", "aic_mte2_ratio", "aic_fixpipe_ratio")
    output = []
    for row, (stage, phase, step) in zip(tasks, labels(config), strict=True):
        if int(row["Block Num"]) != CORES:
            raise ValueError("unexpected AIC block count")
        if step < 0:
            continue
        duration = float(row["Task Duration(us)"])
        total = int(row["aic_total_cycles"])
        ratios = {key: float(row[key]) for key in keys}
        if duration <= 0 or total <= 0 or not all(map(math.isfinite, [duration, *ratios.values()])):
            raise ValueError("invalid PipeUtilization counters")
        cycles = total / CORES
        output.append(dict(stage=stage, phase=phase, step=step, start_us=float(row["Task Start Time(us)"]),
                           task_us=duration, total_cycles=total, mean_cycles_per_aic=cycles,
                           equivalent_mhz=cycles / duration, **ratios))
    return output


def extract(directory, config):
    sources = list(directory.rglob("op_summary_*.csv"))
    if len(sources) != 1:
        raise ValueError(f"expected one msprof op_summary, found {sources}")
    with sources[0].open(encoding="utf-8-sig", newline="") as f:
        tasks = sorted((r for r in csv.DictReader(f) if "routed_six" in r["Op Name"]),
                       key=lambda r: float(r["Task Start Time(us)"]))
    rows = decode(tasks, config)
    samples = []
    for trace in sorted(sources[0].parent.glob("msprof_*.json")):
        events = json.loads(trace.read_bytes())
        if isinstance(events, dict):
            events = events["traceEvents"]
        for event in events:
            name = event.get("name", "")
            if name.startswith("AI Core Freq Die "):
                samples.append(dict(time_us=float(event["ts"]), die=int(name.split()[-1]),
                                    mhz=float(event["args"]["MHz"])))
    stats = []
    for stage in STAGES:
        for phase in ("continuous", "spaced"):
            subset = [r for r in rows if (r["stage"], r["phase"]) == (stage, phase)]
            if not subset:
                continue
            start = subset[0]["start_us"]
            end = subset[-1]["start_us"] + subset[-1]["task_us"]
            sensed = [s["mhz"] for s in samples if start <= s["time_us"] <= end]
            # LP samples are much coarser than a task. Never impute missing observations.
            between = [b["start_us"] - a["start_us"] - a["task_us"] for a, b in zip(subset, subset[1:])
                       if a["step"] != b["step"]]
            med = {key: statistics.median(r[key] for r in subset)
                   for key in subset[0] if key not in ("stage", "phase", "step", "start_us")}
            stats.append(dict(stage=stage, phase=phase, task_count=len(subset), median=med,
                              median_batch_gap_us=statistics.median(between) if between else None,
                              block_sensor_samples=len(sensed),
                              block_sensor_mhz=statistics.median(sensed) if sensed else None))
    data = dict(tasks=rows, frequency_samples=samples, blocks=stats)
    (directory / "counters.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def profile(args):
    # Keep arguments out of msprof's shell command, which must run exactly one application.
    config = dict(vars(args), plan=vars(args.plan), build=str(args.build.resolve()), output=str(args.output.resolve()))
    env = dict(os.environ, MEGAMOE_REPLAY_JOB=json.dumps(config))
    target = args.output.parent.resolve() / "pmu"
    if any(c.isspace() for c in sys.executable):
        raise ValueError("msprof requires a Python executable path without whitespace")
    subprocess.run(
        ["msprof", f"--output={target}", f"--application={sys.executable} -B -m replay.counters",
         "--aic-mode=task-based", "--aic-metrics=PipeUtilization", "--task-time=on",
         "--sys-lp=on", "--sys-lp-freq=100", "--ascendcl=off"],
        cwd=Path(__file__).resolve().parents[1], check=True, env=env,
    )
    result = json.loads((args.output / "rank_0.json").read_bytes())
    if not result.get("complete") or not (args.output / "summary.json").is_file():
        raise RuntimeError("profiled replay failed validation")
    extract(target, result["config"])


if __name__ == "__main__":
    from .cli import launch

    job = argparse.Namespace(**json.loads(os.environ["MEGAMOE_REPLAY_JOB"]))
    job.plan = Plan(**job.plan)
    job.output, job.build = Path(job.output), Path(job.build)
    launch(job, "routed")
