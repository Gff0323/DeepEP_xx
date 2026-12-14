"""Portable route layout. Keys are (source rank, token, TopK slot), in source order."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
from pathlib import Path

import numpy as np

MODELS = {"p1": (7168, 2304, 6, 384), "p2small": (3584, 1792, 8, 256)}
EPS = (16, 32, 64, 128)
AIV = 32
RPN = 8
TILE = 256


@dataclass(frozen=True)
class Shape:
    name: str
    ep: int
    tokens: int = 4096

    def __post_init__(self):
        if self.name not in MODELS or self.ep not in EPS or self.tokens not in (4096, 8192):
            raise ValueError("expected p1/p2small, EP 16/32/64/128, M 4096/8192")

    @property
    def dims(self):
        return MODELS[self.name]

    @property
    def experts(self):
        return self.dims[3] // self.ep

    @property
    def slots(self):
        return self.tokens * self.dims[2]

    @property
    def groups(self):
        h, f, _, _ = self.dims
        base = max((AIV - 1) // (d // 256) + 1 for d in (f, h))
        return base + base % 2

    def widths(self, stage):
        h = self.dims[0]
        if stage in ("x", "dy"):
            return h, h // 32  # two WQEs: data and scale planes
        if stage in ("combine", "dx"):
            return 2 * h, 0
        if stage == "dispatch":
            return {3584: 3744, 7168: 7424}[h], 0
        raise ValueError(f"unknown stage {stage}")


def make_ids(shape, routing, seed, path=None):
    _, _, k, total = shape.dims
    size = (shape.ep, shape.tokens, k)
    if path:
        if routing != "trace":
            raise ValueError("use routing=trace for a real route file")
        ids = np.load(Path(path), allow_pickle=False)
        if (
            ids.shape != size
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= total
            or np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0)
        ):
            raise ValueError("need distinct, in-range expert IDs for every [rank,token,slot]")
    elif routing in ("balanced", "fixed"):
        step = k if routing == "balanced" else 1
        row = (np.arange(shape.tokens)[:, None] * step + np.arange(k)) % total
        ids = np.broadcast_to(row, size)
    elif routing in ("random", "expert_hot", "rank_hot", "node_hot"):
        # Synthetic, independent of framework RNG. Replace collisions by resampling.
        rng = np.random.default_rng(seed)
        ids = np.empty(size, np.int32)
        for rows in ids:
            rows[:, 0] = rng.integers(total, size=shape.tokens)
            if routing != "random":
                limit = {"expert_hot": 1, "rank_hot": shape.experts, "node_hot": RPN * shape.experts}[routing]
                hot = rng.random(shape.tokens) < 0.25
                rows[hot, 0] = rng.integers(limit, size=hot.sum())
            for j in range(1, k):
                due = np.arange(shape.tokens)
                while due.size:
                    rows[due, j] = rng.integers(total, size=due.size)
                    due = due[(rows[due, :j] == rows[due, j : j + 1]).any(axis=1)]
    else:
        raise ValueError("unknown routing or missing --routes")
    return np.ascontiguousarray(ids, dtype="<u2").reshape(shape.ep, shape.slots)


def peer_order(rank, ep):
    nodes = ep // RPN
    order = (1, 0, *range(2, nodes))
    return [((rank // RPN + d) % nodes) * RPN + (rank + i) % RPN for i in range(RPN) for d in order]


def cut(counts, rows):
    """Match the training PeerRowCut water fill, including empty peers and ties."""
    if not 0 <= rows <= sum(counts):
        raise ValueError("cut outside expert")
    lo, hi = 0, max(counts) + 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if sum(min(c, mid) for c in counts) <= rows:
            lo = mid
        else:
            hi = mid
    used = [min(c, lo) for c in counts]
    remain = rows - sum(used)
    for i, n in enumerate(counts):
        if remain and used[i] < n:
            used[i] += 1
            remain -= 1
    return used


def slices(counts, groups, head=0, tail=0):
    """A short expert tail consumes a group. A wave can continue in the next expert."""
    tiles = []
    for e, count in enumerate(counts):
        for start in range(0, count, TILE):
            tiles.append((e, start, min(TILE, count - start)))
    # Reserve an explicit last wave when requested. Never emit empty work.
    i = 0
    if head and tiles:
        yield tiles[:head]
        i = min(head, len(tiles))
    end = max(i, len(tiles) - tail)
    while i < end:
        j = min(end, i + groups)
        yield tiles[i:j]
        i = j
    if end < len(tiles):
        yield tiles[end:]


def owned(n, owner, offset):
    lane = (owner - offset) % AIV
    whole, extra = divmod(n, AIV)
    return lane * whole + min(extra, lane), whole + (lane < extra)


def queue(rank, ep, owner):
    """TrainingUdmaQueueForOwner at e4f796c0 for 32 AIVs and eight ranks per node."""
    if ep < 32:
        return owner
    return (owner & ~3) | ((owner + 3 - rank) % 4)


class Routes:
    def __init__(self, shape, routing="balanced", seed=20260825, path=None):
        self.shape, self.routing = shape, routing
        self.ids = make_ids(shape, routing, seed, path)
        self.digest = sha256(self.ids).hexdigest()
        self.counts = np.array([np.bincount(row, minlength=shape.dims[3]) for row in self.ids])
        self.totals = self.counts.sum(axis=0)
        self.maximum = int(self.totals.reshape(shape.ep, shape.experts).sum(axis=1).max())
        # Global route addresses fit within 32 bits on all four EP sizes.
        self.keys = np.argsort(self.ids.ravel(), kind="stable").astype(np.uint32)
        self.offsets = np.r_[0, self.totals.cumsum()]

    def layout(self, rank, groups, backward=False, head=0, tail=0):
        """Yield all local rows, including local-node holes, before worker slicing."""
        s = self.shape
        first = rank * s.experts
        peers = peer_order(rank, s.ep)
        local_counts = self.totals[first : first + s.experts].tolist()
        ordered = []
        waves = []
        for wave in slices(local_counts, groups, head, tail):
            waves.append(wave)
            for e, tiles in groupby(wave, key=lambda t: t[0]):
                part = list(tiles)
                expert = first + e
                pos = self.offsets[expert]
                begin, end = part[0][1], part[-1][1] + part[-1][2]
                if backward:
                    # Source-sorted communication baseline, not a dHp scheduler simulation.
                    ordered.append(self.keys[pos + begin : pos + end])
                    continue
                counts = self.counts[:, expert].tolist()
                q = [counts[p] for p in peers]
                start, stop = cut(q, begin), cut(q, end)
                bases = np.r_[pos, pos + np.cumsum(counts)]
                for p, a, b in zip(peers, start, stop):
                    if b > a:
                        ordered.append(self.keys[bases[p] + a : bases[p] + b])
        keys = np.concatenate(ordered) if ordered else np.empty(0, np.uint32)
        if len(keys) != sum(local_counts):
            raise ValueError("incomplete expert layout")
        return keys, waves
