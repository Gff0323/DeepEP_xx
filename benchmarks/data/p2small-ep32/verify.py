"""Check this archived EP32 dataset offline and print a JSON summary. Standard library only."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(row, **expected):
    for name, value in expected.items():
        require(math.isclose(float(row[name]), value, rel_tol=0, abs_tol=0.0000051),
                f"Expected {name}={value} in {row}")


def load(manifest):
    data = {}
    for name, info in manifest["files"].items():
        text = (ROOT / name).read_text(encoding="utf-8")  # Canonical LF, including on Windows.
        require(hashlib.sha256(text.encode()).hexdigest() == info["sha256_lf"], f"SHA-256 mismatch: {name}")
        data[name] = list(csv.DictReader(text.splitlines()))
        require(len(data[name]) == info["rows"], f"Row count mismatch: {name}")
    return data


def ranks_by(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    for label, group in groups.items():
        require(sorted(int(r["rank"]) for r in group) == list(range(32)), f"Incomplete {key}={label}")
    return groups


def timer(data, manifest):
    rates = {}
    stages = ranks_by(data["timer-ranks.csv"], "stage")
    for item in data["five-stages.csv"] + data["dx-experts.csv"]:
        stage = item["stage"]
        sample = stages[stage]
        cross_rows = 3072 if stage.startswith("E") else 24576
        stride = int(item["bytes_per_row"])
        size = cross_rows * stride
        spans = []
        for row in sample:
            dt = float(row["end_us"]) - float(row["start_us"])
            require(dt > 0, f"Invalid span: {stage}")
            check(row, span_us=dt, cross_rows=cross_rows, bytes_per_row=stride, GB_s=size / dt / 1000)
            spans.append(dt)
        rate = size / median(spans) / 1000
        check(item, cross_rows=cross_rows, MB=size / 1e6, median_span_us=median(spans),
              GB_s_at_median_span=rate, max_span_us=max(spans), GB_s_at_max_span=size / max(spans) / 1000)
        if not stage.startswith("E"):
            rates[stage] = round(rate, 2)

    waves = ranks_by(data["timer-waves.csv"], "wave")
    for item in data["waves.csv"]:
        sample = waves[item["wave"]]
        width = manifest["timer"]["wave_groups"][int(item["wave"])]
        check(item, groups=width, total_rows=256 * width)
        for row in sample:
            check(row, groups=width, rows=256 * width)
        for op in ("dispatch", "combine"):
            starts = [float(r[op + "_start"]) for r in sample]
            ends = [float(r[op + "_end"]) for r in sample]
            spans = [end - start for start, end in zip(starts, ends)]
            check(item, **{op + "_first_median_us": median(starts), op + "_last_median_us": median(ends),
                           op + "_span_median_us": median(spans)})
    return rates


def replay(data, manifest):
    cases = {(r["batch"], r["case"]): r for r in data["replay.csv"]}
    times = {}
    for batch, info in manifest["replay"].items():
        groups = ranks_by(data[info["samples"]], "case")
        require(set(groups) == set(map(str, info["cases"])), f"Missing cases: {batch}")
        for case, sample in groups.items():
            item = cases[batch, case]
            for row in sample:
                check(row, request_B=int(row["cross_rows"]) * int(item["request_B_per_row"]))
            rows = mean(int(r["cross_rows"]) for r in sample)
            size = mean(int(r["request_B"]) for r in sample)
            maxima = [max(float(r[f"us_{i}"]) for r in sample) for i in range(info["loops"])]
            p50 = median(maxima)
            p95 = sorted(maxima)[math.ceil(0.95 * len(maxima)) - 1]
            check(item, mean_cross_rows=rows, mean_quiet=mean(int(r["quiet"]) for r in sample),
                  p50_us=p50, p95_us=p95, request_GB_s=size / p50 / 1000)
            times[batch, case] = p50
    require(len(times) == len(data["replay.csv"]), "Replay index mismatch")

    pure = {}
    for pair in data["get-pairs.csv"]:
        keys = [(pair["batch"], pair["case_" + order]) for order in "AB"]
        for order, key in zip("AB", keys):
            arm = cases[key]
            require(arm["order"] == order and all(arm[k] == pair[k] for k in
                    ("route", "stage", "owner", "layout", "mean_cross_rows", "request_B_per_row")),
                    f"Inconsistent pair: {key}")
        a, b = (times[k] for k in keys)
        dt = (a + b) / 2
        rows = float(pair["mean_cross_rows"])
        useful = rows * 3696 / dt / 1000
        check(pair, p50_A_us=a, p50_B_us=b, mean_p50_us=dt, payload_B_per_row=3696,
              payload_GB_s=useful, request_GB_s=rows * int(pair["request_B_per_row"]) / dt / 1000)
        if (pair["batch"], pair["route"], pair["owner"], pair["layout"]) == ("pipe", "balanced", "xor4", "pure"):
            pure[pair["stage"]] = round(useful, 2)
    require(pure == {"x": 242.70, "dy": 242.66}, "Unexpected single-GET results")
    return pure


if __name__ == "__main__":
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    data = load(manifest)
    print(json.dumps({"timer_span_GB_s": timer(data, manifest),
                      "balanced_pure_get_payload_GB_s": replay(data, manifest),
                      "replay_cases": len(data["replay.csv"]), "get_pairs": len(data["get-pairs.csv"]),
                      "verified": True}, indent=2))
