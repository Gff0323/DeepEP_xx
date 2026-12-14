"""CPU replay of W8A8 training SendNextDxRowGroup and SendDxRows.

Includes every non-self PUT, even within a node. For each AIV1, window slots
belong to one physical QP. Only completion counts and pending rows are modeled.
GET and dP fences must be placed by the caller using a trace or stated scenario.
"""

from bisect import bisect_right
from itertools import accumulate
from typing import NamedTuple

from .routes import AIV, RPN, TILE, owned


class Span(NamedTuple):
    expert: int
    row: int
    peer: int
    rows: int


def dx_spans(counts, rank, owner):
    """Yield the source-sorted spans for a lane, including local copies.

    counts[local_expert][source_rank] contains the unpadded receive counts.
    Assumes MXFP8 save, MX source replay and BackwardCombine UDMA enabled.
    """
    if not len(counts) or not 0 <= owner < AIV:
        raise ValueError("need at least one expert and a valid owner")
    world = len(counts[0])
    if not 0 <= rank < world:
        raise ValueError("invalid rank")
    ends = []
    for sources in counts:
        values = list(map(int, sources))
        if len(values) != world or min(values) < 0:
            raise ValueError("need nonnegative counts for every source")
        ends.append(list(accumulate(values)))

    # Cached expert plan in FusedTrain. Only the largest eligible expert
    # uses the unrotated dX order, including its packedY prefix.
    hot = None
    if 1 < len(ends) <= 32:
        limit = 2 * sum(e[-1] for e in ends) // max(len(ends), 4)
        for e, prefix in enumerate(ends):
            if prefix[-1] > limit:
                limit = prefix[-1]
                if limit * 31 // (64 * TILE):
                    hot = e

    for e, prefix in enumerate(ends):
        tiles = (prefix[-1] + TILE - 1) // TILE
        for seq in range(tiles):
            tile = seq
            if e != hot and tiles > 1:
                offset = seq // 2 + (seq % 2) * ((tiles + 1) // 2)
                tile = (offset + rank) % tiles
            base = tile * TILE
            first, n = owned(min(TILE, prefix[-1] - base), owner, 0)
            row = base + first
            while row < base + first + n:
                peer = bisect_right(prefix, row)
                stop = min(prefix[peer], base + first + n)
                yield Span(e, row, peer, stop - row)
                row = stop


def replay(events, rank, slots=4, limit=32, replace_one=False):
    """Count one lane's completions from ordered (operation, peer, rows) tuples.

    put has 1..8 rows. get only retires this peer's outstanding dX writes.
    dp clears all slots. A rotating victim advances only on a full miss.
    A hit over the row limit retires and reuses its original slot.
    """
    if slots < 1 or limit < TILE // AIV or rank < 0:
        raise ValueError("invalid slot count, row limit, or rank")
    peers = [-1] * slots
    pending = [0] * slots
    cursor = outstanding = 0
    stats = dict(
        puts=0, rows=0, cross_node_rows=0, quiet=0, cross_node_quiet=0, full_misses=0,
        evict_quiet=0, limit_quiet=0, get_quiet=0, dp_quiet=0, end_quiet=0,
        dp_rows=0, end_rows=0, peak_rows=0, max_peer_rows=0,
    )

    def retire(index, reason):
        nonlocal outstanding
        peer = peers[index]
        if peer < 0:
            return
        stats["quiet"] += 1
        stats["cross_node_quiet"] += int(peer // RPN != rank // RPN)
        stats[reason] += 1
        outstanding -= pending[index]
        peers[index], pending[index] = -1, 0

    def drain(reason):
        for i in range(slots):
            retire(i, reason)

    for action, peer, n in events:
        if action == "dp":
            stats["dp_rows"] += outstanding
            drain("dp_quiet")
            continue
        if peer < 0 or action not in ("put", "get"):
            raise ValueError("invalid operation")
        if peer == rank:
            continue
        if action == "get":
            if peer in peers:
                retire(peers.index(peer), "get_quiet")
            continue
        if not 0 < n <= TILE // AIV:
            raise ValueError("split all M256 tiles into per-owner, per-peer spans")
        stats["puts"] += 1
        stats["rows"] += n
        stats["cross_node_rows"] += n * int(peer // RPN != rank // RPN)
        if peer in peers:
            slot = peers.index(peer)
            if pending[slot] + n > limit:
                retire(slot, "limit_quiet")
        elif -1 in peers:
            slot = peers.index(-1)
        else:
            stats["full_misses"] += 1
            if replace_one:
                slot = cursor
                cursor = (cursor + 1) % slots
                retire(slot, "evict_quiet")
            else:
                drain("evict_quiet")
                slot = 0
        peers[slot] = peer
        pending[slot] += n
        outstanding += n
        stats["peak_rows"] = max(stats["peak_rows"], outstanding)
        stats["max_peer_rows"] = max(stats["max_peer_rows"], pending[slot])
    stats["end_rows"] = outstanding
    drain("end_quiet")
    return stats
