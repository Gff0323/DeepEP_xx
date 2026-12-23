"""Replay dW1 / Unpermute contention. Host path needs NumPy only."""

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("data")
# The low three bits select MTE2, vector reduction, MTE3 respectively.
# Keep the original IDs to audit existing runs without translating their order.
SPLIT2 = (1 << 19) | (1 << 16)
DISJOINT = (1 << 24) | SPLIT2 | 7
MODES = {
    "flow": {
        0: "idle",
        7: "full32",
        SPLIT2 | 7: "split2-wait32",
        SPLIT2 | 1: "split2-read32",
        (1 << 19) | (2 << 16) | 7: "split4-wait32",
        DISJOINT: "split2-disjoint",
    },
    "memup": {0: "idle", 1: "MTE2", 2: "VF", 4: "MTE3", 7: "full32", 31: "full64"},
}
# Number of experts, AIV start offset in system ticks, number of complete blocks.
CONFIG = {"flow": (6, 180000, 30), "memup": (4, 126000, 32)}
COLUMNS = ("block", "mode", "event_us", "aic_us", "aiv_us", "overlap_us", "lane_us", "lane_overlap_us")


def check(condition, name):
    if not condition:
        raise ValueError(name)


def validate_order(modes, profile):
    arms = sorted(MODES[profile])
    check(len(modes) == CONFIG[profile][2] * len(arms), "number of blocks")
    blocks = np.reshape(modes, (-1, len(arms)))
    check(np.all(np.sort(blocks, axis=1) == arms), "incomplete or duplicate arm")
    if profile == "flow":
        check(np.array_equal(blocks[1::2], blocks[::2, ::-1]), "mirror pairs")


def measure(stamp, mode):
    """One launch. Count the union of active AIV windows once per Cube."""
    cube = stamp[:32]
    lo, hi = cube[:, 1], cube[:, 6]
    check(np.all(hi > lo), "AIC interval")
    aiv = stamp[32:]
    active = np.flatnonzero(aiv[:, 1])
    expected = [] if mode == 0 else range(0, 64, 1 if mode == 31 else 2)
    check(np.array_equal(active, expected), "AIV assignment")
    start, end = lo.min(), hi.max()
    span = overlap = 0
    occupied = np.zeros(32, dtype=np.int64)
    if mode:
        left, right = aiv[active, 1], aiv[active, 6]
        check(np.all(right > left), "AIV interval")
        span = right.max() - left.min()
        overlap = max(0, min(end, right.max()) - max(start, left.min()))
        frontier = 0
        for index in np.argsort(left):
            lbound = max(frontier, left[index])
            occupied += np.maximum(0, np.minimum(hi, right[index]) - np.maximum(lo, lbound))
            frontier = max(frontier, right[index])
        check((overlap == 0) == (mode == DISJOINT), "unexpected overlap")
    return (end - start, span, overlap, (hi - lo).mean(), occupied.mean())


def export(raw, profile, dest):
    """Validate the original pre/post checks and emit only anonymous timing statistics."""
    experts, delay, _ = CONFIG[profile]
    pre = json.loads((raw / "checks.json").read_bytes())
    post = json.loads((raw / "post.json").read_bytes())
    check(pre == post, "pre/post mismatch")
    for key in ("ref", "dx"):
        check(re.fullmatch("[0-9a-f]{64}", pre[key]), "invalid digest")
    with np.load(raw / "meas.npz", allow_pickle=False) as src:
        modes, stamp, us = src["modes"], src["stamp"], src["us"]
        check(int(src["delay"]) == delay and int(src.get("first", 4)) == 8 - experts, "protocol")
    check(json.loads((raw / "order.json").read_bytes()) == modes.tolist(), "order")
    check(all(pre[str(int(m))] == pre["ref"] for m in set(modes)), "dW1 mismatch")
    check(stamp.shape == (len(modes), 96, 16) and us.shape == modes.shape, "shape")
    check(np.all(stamp[:, :, 8] == np.r_[np.arange(32), np.arange(64)]), "lane ID")
    check(np.all(stamp[:, :, 7] == modes[:, None]), "mode stamp")
    marks = [1, *range(9, 15), 6] if profile == "flow" else [1, 2, 3, 4, 5, 6]
    check(np.all(np.diff(stamp[:, :32, marks], axis=2) >= 0), "per-expert stamps")
    if profile == "flow":
        proof = json.loads((raw / "proof.json").read_bytes())
        check(proof["mirror"] and proof["shape"] == [6, 3584, 3584, 4096], "flow protocol")
    # The historical four-expert sweep logged additional exploratory arms.
    # Keep only the six controls, preserving block membership and launch order.
    count = len(set(modes))
    check(np.all(np.sort(modes.reshape(-1, count), axis=1) == np.unique(modes)), "raw block")
    keep = np.flatnonzero(np.isin(modes, list(MODES[profile])))
    validate_order(modes[keep], profile)
    csv_data = io.StringIO()
    writer = csv.writer(csv_data, lineterminator="\n")
    writer.writerow(COLUMNS)
    for i in keep:
        ticks = measure(stamp[i], modes[i])
        writer.writerow([i // count, modes[i], f"{us[i]:.9f}", *(f"{v / 1000:.9f}" for v in ticks)])
    content = csv_data.getvalue().encode()
    manifest = dict(
        profile=profile,
        shape=[experts, 3584, 3584, 4096],
        delay_ticks=delay,
        dw_sha256=pre["ref"],
        dx_sha256=pre["dx"],
        raw_sha256=hashlib.sha256((raw / "meas.npz").read_bytes()).hexdigest(),
        csv_sha256=hashlib.sha256(content).hexdigest(),
    )
    dest.mkdir(exist_ok=True)
    with (dest / f"{profile}.csv").open("xb") as out:
        out.write(content)
    with (dest / f"{profile}.json").open("xb") as out:
        out.write((json.dumps(manifest, indent=2) + "\n").encode())


def ratio(delta, exposure, mirrored):
    """Bootstrap complete blocks (flow uses mirror pairs), never individual cores."""
    if np.min(exposure) <= 0:
        return None
    width = 2 if mirrored else 1
    x = delta.reshape(-1, width).sum(axis=1)
    y = exposure.reshape(-1, width).sum(axis=1)
    ix = np.random.default_rng(1211).integers(0, len(x), size=(6000, len(x)))
    lo, hi = np.quantile(x[ix].sum(axis=1) / y[ix].sum(axis=1), [0.025, 0.975])
    return dict(estimate=float(x.sum() / y.sum()), low=float(lo), high=float(hi))


def summarize(profile, data=DATA):
    meta = json.loads((data / f"{profile}.json").read_bytes())
    experts, delay, blocks = CONFIG[profile]
    check(
        meta["profile"] == profile
        and meta["shape"] == [experts, 3584, 3584, 4096]
        and meta["delay_ticks"] == delay,
        "metadata",
    )
    content = (data / f"{profile}.csv").read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(content).hexdigest() == meta["csv_sha256"], "CSV digest")
    rows = np.genfromtxt(io.BytesIO(content), delimiter=",", names=True)
    check(rows.dtype.names == COLUMNS, "columns")
    validate_order(rows["mode"], profile)
    check(np.array_equal(rows["block"], np.repeat(np.arange(blocks), len(MODES[profile]))), "block ID")
    for name in COLUMNS[2:]:
        check(np.all(np.isfinite(rows[name]) & (rows[name] >= 0)), name)
    check(np.all((rows["event_us"] > 0) & (rows["aic_us"] > 0)), "durations")
    zero = np.isin(rows["mode"], [0, DISJOINT])
    check(np.array_equal(rows["overlap_us"] == 0, zero), "overlap")
    base = rows[rows["mode"] == 0]
    result = {}
    for mode, name in MODES[profile].items():
        group = rows[rows["mode"] == mode]
        tail = group["aic_us"] - base["aic_us"]
        lane = group["lane_us"] - base["lane_us"]
        result[name] = dict(
            event_p50_us=float(np.median(group["event_us"])),
            aic_p50_us=float(np.median(group["aic_us"])),
            aiv_p50_us=float(np.median(group["aiv_us"])),
            tail_delta_us=float(tail.mean()),
            tail_exposure_us=float(group["overlap_us"].mean()),
            tail_loss=ratio(tail, group["overlap_us"], profile == "flow"),
            lane_delta_us=float(lane.mean()),
            lane_exposure_us=float(group["lane_overlap_us"].mean()),
            lane_loss=ratio(lane, group["lane_overlap_us"], profile == "flow"),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--profile", choices=MODES)
    args = parser.parse_args()
    profiles = [args.profile] if args.profile else MODES
    print(json.dumps({key: summarize(key, args.data) for key in profiles}, indent=2, allow_nan=False))
