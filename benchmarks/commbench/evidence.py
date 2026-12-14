"""Export measured per-case samples for the solver. Do not fit plans or pool topologies."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from .verify import aggregate


def legacy(doc):
    """Read only the audited EP32/P2 balanced training-order replay, not long-segment ceilings."""
    warm, loops = doc["config"]["warmup"], doc["config"]["loops"]
    ranks = doc["ranks"]
    if len(ranks) != 32 or warm < 1 or loops < 1 or any(len(r["results"]) != len(ranks[0]["results"]) for r in ranks):
        raise ValueError("incomplete legacy session")
    for i, result in enumerate(ranks[0]["results"]):
        cfg = result["config"]
        if cfg["pattern"] != "balanced" or cfg["schedule"] != 4:
            continue
        op, width = cfg["op"], cfg["width"]
        if (
            (op, width) not in (("get", 3744), ("put", 7168))
            or cfg["pack"] != 1
            or cfg["bytes_per_card"] != 24576 * width
        ):
            raise ValueError("unrecognized EP32 replay")
        rows = []
        for rank in ranks:
            x = rank["results"][i]
            if (
                x["config"] != cfg
                or x["verified_bytes"] != cfg["bytes_per_card"]
                or x["verification"] != "timed-final+single-fresh"
                or len(x["ms"]) != warm + loops
                or rank["clock"] != "ACL_EVENT_TIME_LINE"
            ):
                raise ValueError(f"invalid rank {rank['rank']} case {i}")
            rows.append(
                dict(
                    rank=rank["rank"],
                    qp_routes=rank["qp_routes"],
                    verified=True,
                    payload_bytes=x["verified_bytes"],
                    us=[v * 1000 for v in x["ms"][warm:]],
                )
            )
        yield dict(
            source="legacy_ep32_paired",
            traffic="balanced",
            release="unpaced",
            config={k: v for k, v in cfg.items() if k not in ("name", "repeat")},
            **aggregate(rows, 32),
        )


def measured(doc):
    if doc.get("schema") != "commbench/1" or doc.get("status") != "device_verified":
        raise ValueError("expected completed device measurements, not a plan")
    for cfg, result in zip(doc["configs"], doc["results"], strict=True):
        if any(len(r["us"]) != doc["loops"] for r in result["ranks"]):
            raise ValueError("incomplete rounds")
        metrics = aggregate(result["ranks"], cfg["shape"]["ep"])
        if metrics != result["aggregate"]:
            raise ValueError("reported and recomputed metrics disagree")
        yield dict(
            source="commbench/1",
            config=cfg,
            traffic=doc["traffic"],
            release=doc["release"],
            route_sha256=doc["route_sha256"],
            trace_sha256=doc.get("trace_sha256"),
            **metrics,
        )


def export(path):
    data = path.read_bytes()
    doc = json.loads(data)
    digest = sha256(data).hexdigest()
    if (path.parent / "TIMING_INVALID.json").exists():
        raise ValueError("quarantined timing")
    if "checks" in doc and "ranks" in doc:
        if path.with_suffix(".sha256").read_text().split()[0] != digest:
            raise ValueError("report checksum mismatch")
        samples = list(legacy(doc))
    else:
        samples = list(measured(doc))
    if not samples:
        raise ValueError("no compatible measurements")
    # Group only exact repeats in this session. Retain the unpooled rank-max samples.
    by_config = {}
    for sample in samples:
        key = json.dumps(sample["config"], sort_keys=True)
        by_config.setdefault(key, []).append(sample)
    entries = []
    for runs in by_config.values():
        entries.append(
            dict(
                config=runs[0]["config"],
                p50_us=median(r["p50_us"] for r in runs),
                effective_GBps_per_rank=median(r["effective_GBps_per_rank"] for r in runs),
                us_by_run=[r["p50_us"] for r in runs],
                runs=len(runs),
            )
        )
    return dict(
        schema="commbench/samples-1",
        report_sha256=digest,
        session={
            k: doc[k]
            for k in ("probe_sha256", "shmem_sha256", "source_sha256", "hosts_in_rank_order", "warmup", "loops")
            if k in doc
        },
        points=entries,
        samples=samples,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    summary = export(args.report)
    with args.out.open("x", encoding="utf8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    print(f"{len(summary['samples'])} measurements, {len(summary['points'])} distinct configurations")
