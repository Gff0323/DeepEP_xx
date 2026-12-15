"""Non-timed checks for address coverage, rank aggregation and byte-accurate payloads."""

import math
import statistics
import numpy as np

from .routes import RPN

POISON = 0xA5


def check_plan(program):
    """Each cross-node row exactly once; untouched local slots remain poisoned."""
    rank = program.rank
    for i, channel in enumerate(program.channels):
        seen = np.zeros(len(channel.indices) + 1, np.int32)
        if len(channel.indices) > channel.local_rows or np.any(channel.indices >= channel.sym_rows):
            raise ValueError("address out of range")
        for lane in program.lanes:
            for op in lane:
                if op.channel != i or not op.count:
                    continue
                stop = op.first + op.count
                if op.first < 0 or stop > len(channel.indices) or not np.all(channel.peers[op.first : stop] == op.peer):
                    raise ValueError("invalid peer span")
                seen[op.first] += 1
                seen[stop] -= 1
        if not np.array_equal(seen.cumsum()[:-1], channel.peers // RPN != rank // RPN):
            raise ValueError(f"{rank} {channel.stage}: duplicated, missing or same-node transfer")


def chunks(program, nonce):
    """Yield (source?, symmetric?, offset, uint64 contents) in bounded CPU memory.

    PUT sentinels identify the expert rank and the target rank/slot. GET sentinels
    identify source rank/token; distinct padding, stage and scale tags catch aliasing.
    """
    loc = sym = 0
    rank = program.rank
    for number, c in enumerate(program.channels):
        for plane, width in enumerate((c.width, c.scale)):
            if not width:
                continue
            cols = np.arange(width // 8, dtype=np.uint64)
            tag = np.uint64((nonce * 16 + number * 2 + plane) << 48)
            for symmetric, size, offset in ((True, c.sym_rows, sym), (False, c.local_rows, loc)):
                source = symmetric != c.put
                for lo in range(0, size, 512):
                    hi = min(size, lo + 512)
                    block = np.full((hi - lo, len(cols)), 0xA5A5A5A5A5A5A5A5, dtype=np.uint64)
                    stop = hi if symmetric else min(hi, len(c.peers))
                    if lo < stop:
                        other = (
                            (c.expected[lo:stop] if c.put else np.full(stop - lo, rank))
                            if symmetric
                            else c.peers[lo:stop]
                        )
                        rows = np.arange(lo, stop) if symmetric else c.indices[lo:stop]
                        actor = np.full(stop - lo, rank) if source else other
                        receiver = (other if source else np.full(stop - lo, rank)) if c.put else np.zeros(stop - lo)
                        words = (
                            tag
                            | (actor.astype(np.uint64) << 40)
                            | (receiver.astype(np.uint64) << 32)
                            | (rows.astype(np.uint64) << 14)
                        )
                        valid = np.ones(stop - lo, bool) if source else other // RPN != rank // RPN
                        block[np.flatnonzero(valid)] = words[valid, None] + cols
                        if program.case.pipe_layout != "off" and c.stage == "dispatch":
                            # A unique 32-bit pattern for every token/peer/slot, including odd slots.
                            weight = (np.uint32(nonce) << np.uint32(24)) | (actor.astype(np.uint32) << 18) | (
                                rows.astype(np.uint32) << 3)
                            block.view(np.uint32)[np.flatnonzero(valid), -8:] = weight[valid, None] + np.arange(8)
                    yield source, symmetric, offset + lo * width, block
                    if c.unpack_bytes and not symmetric:
                        # Remote source and first local copy are packed. The post-quiet
                        # copy has independent data/scale planes and its own sentinel holes.
                        data = program.case.shape.dims[0]
                        scale = data // 32
                        base = size * width
                        yield False, False, base + lo * data, np.ascontiguousarray(block[:, : data // 8])
                        base += size * data
                        if c.topk is not None:
                            # Packet | data | 256-byte metadata | scales. A local GM row and
                            # its slot are independent of the remote packet's token offset.
                            meta = np.full((hi - lo, 64), 0xA5A5A5A5, dtype=np.uint32)
                            if lo < stop:
                                idx = np.flatnonzero(valid)
                                slot = c.topk[lo:stop][idx] % 8
                                meta[idx, 0] = other[idx]
                                meta[idx, 1] = rows[idx]
                                meta[idx, 2] = slot
                                meta[idx, 3] = block.view(np.uint32)[idx, width // 4 - 8 + slot]
                            yield False, False, base + lo * 256, meta.view(np.uint64)
                            base += size * 256
                        yield False, False, base + lo * scale, np.ascontiguousarray(
                            block[:, data // 8 : (data + scale) // 8]
                        )
            loc += c.local_rows * width
            sym += c.sym_rows * width


def aggregate(rows, ep):
    """ACL device times in us. Count payload once, even for mixed GET+PUT."""
    if sorted(x["rank"] for x in rows) != list(range(ep)):
        raise ValueError("missing or duplicate rank")
    size = len(rows[0]["us"])
    if size < 1 or any(
        len(x["us"]) != size
        or x["verified"] is not True
        or x["qp_routes"] != (ep - RPN) * 32
        or x["payload_bytes"] < 0
        or any(t <= 0 or not math.isfinite(t) for t in x["us"])
        for x in rows
    ):
        raise ValueError("invalid timing, QP audit or payload verification")
    rounds = list(zip(*(x["us"] for x in rows)))
    maxima = [max(ts) for ts in rounds]
    mid = statistics.median(maxima)
    payload = sum(x["payload_bytes"] for x in rows) / ep
    return dict(
        rank_max_us=maxima,
        slowest_rank=[rows[ts.index(max(ts))]["rank"] for ts in rounds],
        p50_us=mid,
        p95_us=sorted(maxima)[math.ceil(0.95 * size) - 1],
        request_bytes_per_rank=payload,
        effective_GBps_per_rank=payload / mid / 1000,
    )
