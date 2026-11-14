"""Host-only checks for configuration, source provenance and fixed routing.

No Torch, NPU, HCCL or external FSDPTurbo import is needed by these tests.
They do not establish that the device adapter runs or meets numerical limits.
"""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import fsdp_baseline as fsdp
import test_mega_moe as runner


class ComparisonConfiguration(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch.object(fsdp, "source_identity", return_value={"root": "fixture"}))

    def reject(self, argv):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.parse_args(argv)

    def test_original_cli_and_cases_remain_default(self):
        args = runner.parse_args(["0,1"])
        self.assertEqual(
            (args.baseline_impl, args.topk_weight_dtype, args.routing_mode), ("smallops", "bf16", "balanced")
        )
        suite = runner.parse_args(["0,1", "--suite", "all"])
        self.assertEqual(len(runner.suite_cases(suite)), 42)

    def test_profile_uses_the_actual_topology_and_allocation(self):
        args = runner.parse_args(["0,1,2,3,4,5,6,7", "--fsdp-profile", "--skip", "precision", "--fsdp-root", "fixture"])
        self.assertEqual((args.seq, args.hidden, args.ffn, args.topk, args.expert_per_rank), (8192, 5120, 2304, 6, 6))
        self.assertEqual(
            (args.topk_weight_dtype, args.data_profile, args.routed_scaling_factor), ("fp32", "equal_weights", 1.0)
        )
        self.assertEqual(fsdp.profile_capacity(args, 8), 49280)
        self.assertEqual(runner.local_mem_bytes(args, 8), 962 * 1024 * 1024)

    def test_description_does_not_initialize_an_execution_environment(self):
        output = io.StringIO()
        with (
            patch.object(runner, "installed_root", side_effect=AssertionError("Must not load wheel")),
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(runner.main(["--fsdp-profile", "--describe", "--fsdp-root", "fixture"]), 0)
        record = json.loads(output.getvalue())
        self.assertEqual(record["execution"], "DESCRIPTION_ONLY_NO_TORCH_NO_DEVICE")
        self.assertEqual(record["ep_size"], 8)

    def test_profile_rejects_implicit_devices_shape_overrides_and_precision(self):
        common = ["--fsdp-profile", "--fsdp-root", "fixture"]
        self.reject(common + ["--skip", "precision"])
        self.reject(["0,1"] + common + ["--skip", "precision"])
        self.reject(["0,1,2,3,4,5,6,7"] + common)
        self.reject(common + ["--describe", "--seq", "4096"])
        self.reject(common + ["--describe", "--suite", "model"])
        self.reject(common + ["--describe", "--baseline", "off"])
        self.reject(common + ["--describe", "--local-mem-size", str(2 * 1024 * 1024)])


class RoutingAndStatistics(unittest.TestCase):
    def test_fixed_route_preserves_the_original_nonuniform_tail(self):
        counts = fsdp.fixed_counts(8192, 6, 48, 8)
        self.assertEqual([sum(values) for values in counts], [49128, 49248, 49248, 49248, 49248, 49168, 48968, 48960])
        self.assertEqual(sum(map(sum, counts)), 8 * 8192 * 6)
        self.assertEqual(counts[0], [8168, 8176, 8184, 8192, 8200, 8208])

    def test_tail_counts_match_direct_token_routing_at_other_shapes(self):
        for tokens, topk, experts, world in [(1, 3, 8, 2), (129, 4, 4, 2), (53, 6, 48, 8)]:
            direct = [0] * experts
            for token in range(tokens):
                for slot in range(topk):
                    direct[(token + slot) % experts] += world
            self.assertEqual(
                [value for values in fsdp.fixed_counts(tokens, topk, experts, world) for value in values], direct
            )


class SourceProvenance(unittest.TestCase):
    def test_changed_or_missing_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "entry.py"
            path.write_bytes(b"original source\n")
            manifest = {
                "fsdp_source": {
                    "revision": "fixture",
                    "files": {"entry.py": hashlib.sha256(path.read_bytes()).hexdigest()},
                }
            }
            with patch.object(fsdp, "profile_config", return_value=manifest):
                self.assertEqual(fsdp.source_identity(directory)["recorded_revision"], "fixture")
                path.write_bytes(b"changed source\n")
                with self.assertRaisesRegex(ValueError, "snapshot mismatch"):
                    fsdp.source_identity(directory)
                path.unlink()
                with self.assertRaises(FileNotFoundError):
                    fsdp.source_identity(directory)


if __name__ == "__main__":
    unittest.main()
