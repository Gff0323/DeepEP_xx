"""Replay paired FP32 owner-drain interference measurements, without a wheel or device."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from .traffic import require

DEFAULT = Path(__file__).parent / "data" / "fc32"
# The capture protocol injects at most once per owner lane. Values in microseconds.
PULSES = ((0, 0), (160, 160), (480, 480), (1600, 1600), (480, 0), (0, 480))
MEDIANS = ("delayed_us", "marker_t", "drain_end", "sum_end", "dp_e", "dx_e", "u_e", "avg_drain_overlap")
DIFFS = ("sum0", "suma", "U", "DP", "DX", "X")


def read_checked(folder, meta, name):
    raw = (folder / name).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == meta["sha256_lf"][name], f"checksum: {name}")
    return list(csv.DictReader(raw.decode("utf-8").splitlines()))


def _group(copies):
    return "heavy" if copies >= 3 else "light" if copies else "nonowner"


def _frames(rows, world, modes):
    """Validate every frame against the common mode order and stable per-rank placement."""
    counts = Counter(modes)
    require(set(counts) == set(range(len(PULSES))) and len(set(counts.values())) == 1, "mode counts")
    require(len(rows) == world * len(modes), "frame count")
    seen, placement = set(), {}
    groups = defaultdict(list)
    bins = {}
    for row in rows:
        rank, frame, mode, rep = (int(row[k]) for k in ("r", "frame", "mode", "repeat"))
        require(0 <= rank < world and 0 <= frame < len(modes), "frame range")
        require((rank, frame) not in seen, "duplicate rank/frame")
        seen.add((rank, frame))
        require(modes[frame] == mode and modes[:frame].count(mode) == rep, "mode order")
        slots, copies = int(row["slots"]), int(row["copies"])
        require(0 <= slots <= copies and bool(copies) == bool(slots), "home counts")
        require(placement.setdefault(rank, (slots, copies)) == (slots, copies), "placement changed")
        group = _group(copies)
        a, b = PULSES[mode]
        shifted = (24 * bool(a) + 8 * bool(b)) if copies else 0
        require(int(row["marks"]) == (32 if copies else 0) and int(row["shifted"]) == shifted, "lane coverage")
        require(bool(row["delayed_us"]) == bool(shifted), "pulse absent or unexpected")
        require(bool(row["sum_end"]) == bool(row["marker_t"]) == bool(copies), "owner scope")
        elapsed = float(row["kernel"])
        values = {k: float(row[k]) if row[k] else None for k in MEDIANS}
        require(math.isfinite(elapsed) and elapsed > 0, "kernel time")
        require(all(0 <= v <= elapsed for v in values.values() if v is not None), "invalid frame time")
        require(all(values[k] is not None for k in MEDIANS[2:] if k != "sum_end"), "missing local endpoint")
        if shifted:
            require(values["delayed_us"] >= max(a, b), "truncated pulse")
        groups[group, mode].append(values)
        if not mode:
            continue
        # Each eligible bin is present even when none of its lanes matched the control.
        if not copies:
            bins[rank, mode, rep, "nonowner"] = (group, 32)
        else:
            bins[rank, mode, rep, "active"] = (group, shifted)
            if shifted < 32:
                bins[rank, mode, rep, "untouched"] = ("untouched", 32 - shifted)

    summaries = []
    for (group, mode), items in sorted(groups.items()):
        times = {}
        for key in MEDIANS:
            vals = [x[key] for x in items if x[key] is not None]
            times[key] = round(median(vals), 4) if vals else None
        summaries.append(dict(group=group, mode=mode, rank_frames=len(items), median_us=times))
    return summaries, bins


def _matched(rows, bins):
    """Weight by matched lanes. Never filter out lanes with negative or zero overlap change."""
    seen = set()
    groups = defaultdict(list)
    for row in rows:
        key = int(row["r"]), int(row["mode"]), int(row["repeat"]), row["phase"]
        require(key in bins and key not in seen, "unexpected or duplicate pair")
        seen.add(key)
        group, capacity = bins[key]
        lanes = int(row["lanes"])
        require(0 <= lanes <= capacity, "lane count")
        values = {k: float(row[k]) for k in ("t0", "t1", *DIFFS)}
        require(all(math.isfinite(v) for v in values.values()), "invalid pair time")
        if not lanes:
            require(not any(values.values()), "nonempty unmatched bin")
        else:
            require(min(values["t0"], values["t1"]) > 0, "missing matched dW1")
            require(all(-values["t1"] <= values[k] <= values["t0"] for k in DIFFS), "overlap out of range")
        groups[group, key[1]].append((lanes, values))
    require(len(seen) == len(bins), "missing pair")

    results = []
    for (group, mode), pairs in sorted(groups.items()):
        count = sum(n for n, _ in pairs)
        total = {k: math.fsum(v[k] for _, v in pairs) for k in ("t0", "t1", *DIFFS)}
        deltas = {"dw1": total["t0"] - total["t1"], **{k: total[k] for k in DIFFS}}
        means = {k: round(v / count, 6) if count else None for k, v in deltas.items()}
        results.append(dict(group=group, mode=mode, matched_lanes=count, control_minus_trial_us=means))
    return results


def replay(folder=DEFAULT):
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_bytes())
    require(meta["schema"] == 1 and meta["timer"] and meta["config"]["weight_grad_dtype"] == "fp32",
            "requires FP32 Timer intervention data")
    frames, bins = _frames(read_checked(folder, meta, "frames.csv"), meta["world"], meta["modes"])
    matched = _matched(read_checked(folder, meta, "matched.csv"), bins)
    return dict(capture=meta["capture"], route=meta["route"], plan_digest=meta["plan_digest"],
                ranks=meta["world"], frames_per_rank=len(meta["modes"]), pulses_us=PULSES,
                frame_groups=frames, matched_groups=matched)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=DEFAULT)
    print(json.dumps(replay(parser.parse_args().folder), indent=2, allow_nan=False))
