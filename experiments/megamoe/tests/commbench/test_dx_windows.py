import unittest

from .dx_windows import Span, dx_spans, replay
from .routes import AIV


class DxWindows(unittest.TestCase):
    def test_owner_partition(self):
        counts = [[0, 3, 0, 240, 7, 12], [0] * 6, [256, 0, 9, 8, 0, 0]]
        actual = []
        for lane in range(AIV):
            for item in dx_spans(counts, 1, lane):
                self.assertLessEqual(item.rows, 8)
                actual.extend((item.expert, r, item.peer) for r in range(item.row, item.row + item.rows))
        expected = []
        for e, sources in enumerate(counts):
            row = 0
            for peer, n in enumerate(sources):
                expected.extend((e, r, peer) for r in range(row, row + n))
                row += n
        self.assertEqual(sorted(actual), expected)
        self.assertEqual(list(dx_spans(counts, 1, 0))[:2], [Span(0, 256, 5, 1), Span(0, 0, 1, 3)])

    def test_hot_expert_and_odd_rotation(self):
        counts = [[0, 1025, 0], [0, 0, 0]]
        self.assertEqual([s.row for s in dx_spans(counts, 1, 0)], list(range(0, 1025, 256)))
        spans = list(dx_spans([counts[0]], 1, 0))
        self.assertEqual([s.row // 256 for s in spans], [1, 4, 2, 0, 3])

    def test_ep32_period(self):
        for experts in (6, 8):
            events = [("put", s.peer, s.rows) for s in dx_spans([[128] * 32] * experts, 0, 0)]
            old = replay(events, 0)
            self.assertEqual(old["quiet"], 15 * experts)
            self.assertEqual(old["cross_node_quiet"], 12 * experts)
            self.assertEqual(replay(events, 0, 8, 64, True)["quiet"], old["quiet"])
            new = replay(events, 0, 16, 64, True)
            self.assertEqual(new["quiet"], 15)
            self.assertEqual(new["cross_node_quiet"], 12)
            self.assertEqual(new["max_peer_rows"], experts * 8)
            self.assertEqual(new["end_rows"], 15 * experts * 8)

    def test_slot_reuse_and_fences(self):
        put = lambda peer: ("put", peer, 8)
        items = [put(1), put(2), put(3), ("get", 2, 0), put(4), put(5), put(3), put(3), ("dp", -1, 0)]
        d = replay(items, 0, 2, 16, True)
        # Evict peer 1. GET frees peer 2. The free-slot refill leaves
        # the eviction cursor at slot 1, so peer 3 survives the next miss.
        self.assertEqual((d["full_misses"], d["get_quiet"], d["limit_quiet"]), (2, 1, 1))
        self.assertEqual((d["dp_quiet"], d["dp_rows"], d["end_quiet"]), (2, 16, 0))
        self.assertEqual(d["quiet"], 6)
        self.assertEqual(replay([put(0)], 0)["quiet"], 0)
        self.assertEqual(replay([put(1), put(2), put(3)], 0, 2)["evict_quiet"], 2)

    def test_empty_and_invalid(self):
        self.assertEqual(replay([], 0)["quiet"], 0)
        with self.assertRaises(ValueError):
            list(dx_spans([[1, -1]], 0, 1))
        with self.assertRaises(ValueError):
            replay([("put", 2, 9)], 0)
