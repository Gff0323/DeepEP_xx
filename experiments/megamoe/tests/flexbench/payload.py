"""Calculate FP32 replica-to-owner payloads from archived nonempty guest slots."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .contention import read_checked
from .traffic import require

DEFAULT = Path(__file__).parent / "data" / "owner"


def summarize(info, edges):
    world, width = info["world"], info["ranks_per_node"]
    cfg, status = info["config"], info["exit_codes"]
    home, h, f = cfg["expert_per_rank"], cfg["hidden"], cfg["ffn"]
    require(info["timer"] and cfg["weight_grad_dtype"] == "fp32", "FP32 Timer captures only")
    require(min(width, home, h, f) > 0 and world >= width and world % width == 0, "shape")
    require(len(status) == world // width, "missing exit codes")
    # These totals cover the base QPs of ordered inter-node pairs, not extra queues.
    pairs = world * (world - width)
    require(info["base_qps"] == {"6p": 24 * pairs, "2p": 8 * pairs}, "base QP totals")
    require(len(edges) == info["copies"], "missing guest rows")
    seen = set()
    links, incoming = Counter(), Counter()
    per_copy = 12 * h * f
    for row in edges:
        src, slot, expert, count, owner, remote, size = (
            int(row[k]) for k in ("source", "slot", "expert", "rows", "owner", "remote", "fp32_bytes"))
        require(0 <= src < world and home <= slot < 2 * home and count > 0, "invalid guest")
        require((src, slot) not in seen, "duplicate guest")
        seen.add((src, slot))
        require(0 <= owner < world and owner != src and expert // home == owner, "invalid owner")
        require(remote == (src // width != owner // width), "locality")
        require(size == per_copy, "invalid FP32 byte count")
        links[src, owner] += size
        incoming[owner] += size
    total = sum(incoming.values())
    across = sum(n for (s, t), n in links.items() if s // width != t // width)
    peak = max(incoming.values(), default=0)
    return dict(world=world, route=info["route"], exit_codes=status, diagnostic_only=any(status),
                base_qps=info["base_qps"], active_guests=len(edges), owners=len(incoming),
                local_bytes=total - across, cross_node_bytes=across, total_bytes=total,
                max_owner_bytes=peak, max_owners=sorted(r for r in incoming if incoming[r] == peak),
                links=[dict(source=s, owner=t, fp32_bytes=n) for (s, t), n in sorted(links.items())])


def replay(folder=DEFAULT):
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_bytes())
    require(meta["schema"] == 1 and meta["captures"], "missing captures")
    result = {}
    for tag, info in meta["captures"].items():
        require(tag.isalnum(), "invalid capture identifier")
        result[tag] = summarize(info, read_checked(folder, meta, tag + ".csv"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=DEFAULT)
    print(json.dumps(replay(parser.parse_args().folder), indent=2))
