"""CPU-only checks for the FP32 SUM intervention archive."""
from collections import Counter
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from . import contention, payload


class TestContention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = contention.DEFAULT
        cls.meta = json.loads((folder / "manifest.json").read_bytes())
        cls.frames = contention.read_checked(folder, cls.meta, "frames.csv")
        cls.matched = contention.read_checked(folder, cls.meta, "matched.csv")
        _, cls.bins = contention._frames(cls.frames, cls.meta["world"], cls.meta["modes"])

    def test_replay_and_negative_controls(self):
        result = contention.replay()
        self.assertEqual((result["ranks"], result["frames_per_rank"]), (32, 24))
        frames = {(v["group"], v["mode"]): v for v in result["frame_groups"]}
        self.assertEqual(len(frames), 18)
        self.assertEqual(sum(v["rank_frames"] for v in frames.values()), 768)
        self.assertIsNone(frames["nonowner", 0]["median_us"]["sum_end"])
        self.assertEqual(frames["light", 3]["rank_frames"], 40)
        for mode, expected in enumerate((4296.25, 4239.74, 4191.27, 4072.38, 4294.71, 4216.34)):
            self.assertEqual(round(frames["heavy", mode]["median_us"]["drain_end"], 2), expected)

        pairs = {(v["group"], v["mode"]): v for v in result["matched_groups"]}
        self.assertEqual(sum(v["matched_lanes"] for v in pairs.values()), 8856)
        self.assertEqual(Counter(k[0] for k in pairs), dict(heavy=5, light=5, nonowner=5, untouched=2))
        self.assertEqual(pairs["heavy", 5]["matched_lanes"], 66)
        for mode, expected in enumerate((-2.29, 11.22, 78.28, 0.90, 20.86), 1):
            self.assertEqual(round(pairs["heavy", mode]["control_minus_trial_us"]["dw1"], 2), expected)
        self.assertAlmostEqual(pairs["heavy", 5]["control_minus_trial_us"]["sum0"], 128.72, places=2)

    def test_frame_coverage(self):
        for change, message in (({"repeat": "1"}, "order"), ({"shifted": "0"}, "coverage"),
                                ({"u_e": "nan"}, "frame time"), ({"copies": "2"}, "placement")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                rows = list(self.frames)
                rows[1] = dict(rows[1], **change)
                contention._frames(rows, self.meta["world"], self.meta["modes"])
        with self.assertRaisesRegex(ValueError, "duplicate rank/frame"):
            contention._frames([self.frames[1], *self.frames[1:]], self.meta["world"], self.meta["modes"])

    def test_pairs(self):
        with self.assertRaisesRegex(ValueError, "missing pair"):
            contention._matched(self.matched[:-1], self.bins)
        for change, message in (({"lanes": "33"}, "lane count"), ({"suma": "inf"}, "pair time"),
                                ({"phase": "nonowner"}, "unexpected")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                contention._matched([dict(self.matched[0], **change), *self.matched[1:]], self.bins)

    def test_lf_and_tampering(self):
        raw = (contention.DEFAULT / "frames.csv").read_bytes().replace(b"\r\n", b"\n")
        with patch.object(Path, "read_bytes", return_value=raw.replace(b"\n", b"\r\n")):
            self.assertEqual(contention.read_checked(contention.DEFAULT, self.meta, "frames.csv"), self.frames)
        with patch.object(Path, "read_bytes", return_value=raw + b"\n"), self.assertRaisesRegex(ValueError, "checksum"):
            contention.read_checked(contention.DEFAULT, self.meta, "frames.csv")


class TestPayload(unittest.TestCase):
    def test_effective_bytes(self):
        mib = 1 << 20
        data = payload.replay()
        ep32, ep64 = data["FR50T"], data["FG51T"]
        self.assertFalse(ep32["diagnostic_only"])
        self.assertEqual(ep64["exit_codes"], [137] * 8)
        self.assertTrue(ep64["diagnostic_only"])
        self.assertEqual(ep32["max_owners"], [19, 20])
        self.assertIn(dict(source=6, owner=19, fp32_bytes=147 * mib), ep32["links"])
        for run, copies, local, cross, peak in ((ep32, 28, 441, 1617, 294), (ep64, 64, 1890, 10206, 756)):
            self.assertEqual(run["active_guests"], copies)
            self.assertEqual(run["local_bytes"], local * mib)
            self.assertEqual(run["cross_node_bytes"], cross * mib)
            self.assertEqual(run["total_bytes"], (local + cross) * mib)
            self.assertEqual(run["max_owner_bytes"], peak * mib)

    def test_edge_consistency(self):
        meta = json.loads((payload.DEFAULT / "manifest.json").read_bytes())
        info = meta["captures"]["FR50T"]
        rows = contention.read_checked(payload.DEFAULT, meta, "FR50T.csv")
        for change in ({"rows": "0"}, {"owner": "-1"}, {"remote": "2"}, {"fp32_bytes": "4"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                payload.summarize(info, [dict(rows[0], **change), *rows[1:]])
        with self.assertRaisesRegex(ValueError, "duplicate guest"):
            payload.summarize(info, [rows[1], *rows[1:]])
        with self.assertRaisesRegex(ValueError, "base QP"):
            payload.summarize(dict(info, base_qps={"6p": 0, "2p": 0}), rows)
