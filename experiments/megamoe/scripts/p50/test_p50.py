"""Mocked orchestration, device admission, scheduling, and measurement checks."""

import contextlib
import gzip
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import controller
import host
import protocol
import quality
import verify


def state(*, healthy=True, mount="nfs 192.0.2.1:/share /share", **extra):
    snapshot = dict(ok=list("01234567") if healthy else list("1234567"), idle=list("01234567"),
                    npu_pids=[], fuser_pids=[], reserved={})
    snapshot.update(extra)
    return dict(snapshot=snapshot, environment=dict(mount=mount, uid=1001, gid=1001))


def source():
    return dict(commit="1" * 40, tree="2" * 40, nodes=list(protocol.NODE_ORDER[:4]),
                image="sha256:" + "3" * 64, pipeline="auto", planner="device", protocol="4" * 64,
                route_sha256=protocol.ROUTE_SHA256, meta_sha256=protocol.META_SHA256, capacity=78080, frames=1)


class SelectionTests(unittest.TestCase):
    def test_prepares_the_exact_protocol_from_the_controller(self):
        node = "lab1-1"
        runner = object.__new__(controller.Benchmark)
        runner.nodes, runner.lead, runner.run_id = [node], node, "test-run"
        runner.root, runner.run = "/share/bench", "/share/bench/results/test-run"
        runner.config = dict(account="runner", group=1001, inputs={"directory": "/share/inputs"})
        runner.lock = source()
        runner.ssh, runner.write, runner.publish = Mock(), Mock(), Mock()
        payload = {"controller.py": b"local controller version\n", "worker.py": b"local worker version\n"}
        with contextlib.redirect_stdout(io.StringIO()):
            runner.prepare(payload, {node: state()})
        staging = runner.ssh.run.call_args_list[1]
        with tarfile.open(fileobj=io.BytesIO(staging.kwargs["data"]), mode="r:gz") as archive:
            for name, expected in payload.items():
                self.assertEqual(archive.extractfile(name).read(), expected)
            self.assertEqual(json.load(archive.extractfile("source_lock.json")), runner.lock)
        self.assertNotIn("/share/bench/p50/", staging.args[1])

    def test_atomic_metadata_failover_preserves_device_order(self):
        cohort = list(protocol.NODE_ORDER[:4])
        runner = object.__new__(controller.Benchmark)
        runner.nodes, runner.lead, runner.run = cohort[:], cohort[0], "/share/run"
        runner.ssh = Mock()
        runner.ssh.run.side_effect = [RuntimeError("transport interrupted"), None]
        runner.write("summary.json", b"payload")
        self.assertEqual(runner.nodes, cohort)
        self.assertEqual(runner.lead, cohort[1])
        a, b = runner.ssh.run.call_args_list
        self.assertNotEqual(a.args[1], b.args[1])
        self.assertIn("sha256sum -c", b.args[1])
        self.assertEqual(gzip.decompress(b.kwargs["data"]), b"payload")


    def test_auto_uses_healthy_idle_common_share(self):
        states = dict.fromkeys(protocol.NODE_ORDER, state())
        states["lab1-5"] = state(fuser_pids=[4321])
        states["lab1-6"] = state(reserved={"0": ["reserved"]})
        states["lab1-7"] = state(healthy=False)
        states["lab1-3"] = state(mount="nfs 192.0.2.2:/share /share")
        with self.assertRaises(controller.BusyError):
            controller.select_cohort(states, None)
        states["lab1-6"] = state()
        self.assertEqual(controller.select_cohort(states, None), ["lab1-1", "lab1-2", "lab1-6", "lab1-8"])

    def test_explicit_cohort_preserves_order_or_fails(self):
        states = dict.fromkeys(protocol.NODE_ORDER, state())
        order = ["lab1-6", "lab1-1", "lab1-5", "lab1-2"]
        self.assertEqual(controller.select_cohort(states, order), order)
        states["lab1-1"] = state(healthy=False, npu_pids=[1234])
        with self.assertRaises(controller.BusyError):
            controller.select_cohort(states, order)
        self.assertEqual(controller.select_cohort(states, order, probe_only=True), order)

    def test_fallback_rack_requires_four_nodes_and_keeps_lab1_priority(self):
        primary = ["lab1-1", "lab1-2", "lab1-5", "lab1-6"]
        alternate = ["lab11-1", "lab11-2", "lab11-5", "lab11-8"]
        states = dict.fromkeys(primary + alternate[:-1], state())
        states[primary[-1]] = state(healthy=False)
        with self.assertRaises(controller.BusyError):
            controller.select_cohort(states, None)
        states[alternate[-1]] = state()
        self.assertEqual(controller.select_cohort(states, None), alternate)
        states[primary[-1]] = state()
        self.assertEqual(controller.select_cohort(states, None), primary)

    def test_cli_modes_and_eligibility(self):
        args = controller.arguments(["--timer-only", "--reference", "p50-pass", "--pipeline", "legacy",
                                     "--planner", "owner_cost"])
        self.assertEqual((args.reference, args.pipeline, args.planner), ("p50-pass", "legacy", "owner_cost"))
        invalid = (("--timer-only",), ("--reference", "a"), ("--timer-only", "--reference", "../a"),
                   ("--probe", "--perf-only"), ("--nodes", "lab1-1,lab1-2,lab1-4,lab1-5"),
                   ("--nodes", "lab11-1,lab11-2,lab1-5,lab11-6"),
                   ("--nodes", "lab1-1,lab1-1,lab1-5,lab1-6"))
        for argv in invalid:
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                controller.arguments(argv)

    def test_timer_reference_source_and_order(self):
        original = source()
        protocol.validate_reference(source(), original)
        for change in (dict(nodes=original["nodes"][::-1]), dict(commit="b" * 40), dict(planner="owner_cost"),
                       dict(pipeline="legacy"), dict(route_sha256="1" * 64), dict(protocol="0" * 64)):
            with self.assertRaises(ValueError):
                protocol.validate_reference(dict(original, **change), original)


class HostSafetyTests(unittest.TestCase):
    def test_admission_selects_nfs_past_autofs(self):
        args = dict(root="/share/p50", image="sha256:abcd", interface="data0.172", data_host="192.0.2.3")
        with patch.object(host.Path, "is_dir", return_value=True), patch.object(host.os, "access", return_value=True), \
                patch.object(host.os, "getuid", return_value=1001, create=True), \
                patch.object(host.os, "getgid", return_value=1001, create=True), patch.object(host, "read", side_effect=[
                    "autofs systemd-1 /share\nnfs 192.0.2.2:/share /share", args["image"], "data0.172 UP 192.0.2.3/24",
                ]):
            self.assertEqual(host.environment(args)["mount"], "nfs 192.0.2.2:/share /share")

    def test_release_only_removes_exact_owned_id(self):
        full_id = "a" * 64
        running = dict(returncode=0, stdout=f"{full_id} other-owner 1234\n", stderr="")
        removed = dict(returncode=0, stdout="", stderr="")
        with patch.object(host.subprocess, "run", return_value=SimpleNamespace(**running)) as popen:
            with self.assertRaises(RuntimeError):
                host.stop_own("candidate", "this-run")
            self.assertEqual(popen.call_count, 1)
        running["stdout"] = f"{full_id} this-run 1234\n"
        with patch.object(host.subprocess, "run", side_effect=[SimpleNamespace(**running), SimpleNamespace(**removed)]) as popen:
            host.stop_own("candidate", "this-run")
            self.assertEqual(popen.call_args.args[0], ["docker", "rm", "-f", full_id])

    def test_externally_owned_device_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            proc = base / "101"
            proc.mkdir()
            cid = "a" * 64
            (proc / "stat").write_text("101 (python) S " + "0 " * 18 + "12345")
            (proc / "cgroup").write_text(f"0::/docker/{cid}\n")
            owned = {}
            host.verify_holders([101], cid, owned, base)
            self.assertEqual(owned, {101: "12345"})
            (proc / "cgroup").write_text("0::/foreign\n")
            with self.assertRaisesRegex(RuntimeError, "External"):
                host.verify_holders([101], cid, owned, base)

    def test_driver_inventory_and_reservation(self):
        raw = "\n".join(f"udevid {index} details\n" for index in range(8))
        found = host.driver_reservations(raw + "shared dev used by ns id 4921\n")
        self.assertEqual(found["7"], ["shared dev used by ns id 4921"])
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            host.driver_reservations(raw.split("udevid 7")[0])
        occupied = dict(reserved={"7": found["7"]}, npu_processes={})
        with patch.object(host.os, "readlink", return_value="pid:[4921]"):
            host.verify_reservations(occupied, "a" * 64, 1001)
        with patch.object(host.os, "readlink", return_value="pid:[5555]"):
            with self.assertRaisesRegex(RuntimeError, "Unverified driver reservation"):
                host.verify_reservations(occupied, "a" * 64, 1001)

    def test_driver_owner_needs_continuous_pid_evidence(self):
        claim = {"0": ["has used by container, ns id 0"]}
        cid = "a" * 64
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory)
            holder = proc / "71"
            holder.mkdir()
            (holder / "stat").write_text("71 (worker) S " + "0 " * 18 + "12345")
            (holder / "cgroup").write_text(f"0::/docker/{cid}\n")
            with patch.object(host, "driver_namespaces", return_value={"0": 71}):
                host.verify_reservations(dict(reserved=claim, npu_processes={}), cid, 0, proc)
            with patch.object(host, "driver_namespaces", return_value={}):
                host.verify_reservations(dict(reserved=claim, npu_processes={"0": [71]}), cid, 0, proc)
                with self.assertRaises(host.UnverifiedReservation):
                    host.verify_reservations(dict(reserved=claim, npu_processes={"1": [71]}), cid, 0, proc)
                (holder / "cgroup").write_text("0::/unrelated\n")
                with self.assertRaises(host.UnverifiedReservation):
                    host.verify_reservations(dict(reserved=claim, npu_processes={"0": [71]}), cid, 0, proc)


class BenchmarkOrderTests(unittest.TestCase):
    def simulate(self, argv, failure=None):
        with tempfile.TemporaryDirectory() as directory:
            args = controller.arguments(argv)
            bench = controller.Benchmark(dict(root="/share/bin"), args, Path(directory))
            recorder = Mock()
            for action in ("discover", "cache", "probe", "supervise", "cpu_action", "read", "publish", "host_logs"):
                recorder.attach_mock(Mock(name=action), action)
                setattr(bench, action, getattr(recorder, action))
            bench.read.return_value = json.dumps({"accuracy": {}})
            if failure:
                getattr(bench, failure).side_effect = ValueError("invalid stage")
                with self.assertRaises(ValueError):
                    bench.execute()
            else:
                with contextlib.redirect_stdout(io.StringIO()):
                    bench.execute()
            return [(item[0], item[1]) for item in recorder.mock_calls if item[0] not in ("publish", "read", "host_logs")]

    def test_default_orders_perf_then_timer_and_render(self):
        self.assertEqual(self.simulate([]), [
            ("discover", ()), ("cache", ("perf",)), ("probe", ("perf",)),
            ("cache", ("timer",)), ("probe", ("timer",)), ("supervise", ("perf",)),
            ("cpu_action", ("perf", "verify", None)), ("supervise", ("timer",)),
            ("cpu_action", ("timer", "verify", None)), ("cpu_action", ("timer", "render", None)),
        ])

    def test_cpu_only_and_failed_perf_cannot_launch_timer(self):
        self.assertNotIn("supervise", dict(self.simulate(["--probe"])))
        self.assertEqual(self.simulate([], "supervise")[-1], ("supervise", ("perf",)))
        self.assertEqual(self.simulate(["--perf-only"])[-1], ("cpu_action", ("perf", "verify", None)))


class VerificationTests(unittest.TestCase):
    def test_all_256_timer_hashes_and_dtypes(self):
        hashes = dict.fromkeys(protocol.OUTPUTS, "a" * 64)
        specs = dict.fromkeys(protocol.OUTPUTS, dict(dtype="torch.bfloat16", shape=[1]))
        reference = [dict(rank=rank, output_sha256=hashes, output_tensor_specs=specs, plan_digest="b" * 64,
                          native=dict(forward_mask=31, backward_mask=15, abi=5)) for rank in range(32)]
        timer = [dict(item, entry_exact=True, timer_exact=True, timer_output_sha256=hashes,
                      timer_output_tensor_specs=specs, timer_plan_digest="b" * 64) for item in reference]
        verify.same_hashes(reference, timer)
        timer[-1]["timer_output_sha256"] = dict(hashes, shared_dw2="c" * 64)
        with self.assertRaisesRegex(ValueError, "Rank 31"):
            verify.same_hashes(reference, timer)

    def test_unsplit_dw_gate_keeps_v23_tolerance(self):
        hashes = dict.fromkeys(protocol.OUTPUTS, "a" * 64)
        report = dict(rank=0, bitwise_equal=dict.fromkeys(protocol.OUTPUTS, True), outputs_finite=True,
                      output_sha256=hashes, output_tensor_specs=dict.fromkeys(protocol.OUTPUTS, {}),
                      weight_grad_dtypes=dict.fromkeys(("dw1", "dw2", "shared_dw1", "shared_dw2"), "torch.bfloat16"),
                      udma_stages=31, registered_weight_planes=8, identity_execution=False,
                      fixed_owner_dw={name: [dict(expert=index, max_abs=1, nonfinite=0, relative_l2=.02)
                                            for index in range(8)] for name in ("dw1", "dw2")})
        self.assertEqual(quality.validate_numeric(report), [.02] * 16)
        with self.assertRaisesRegex(ValueError, "missing unsplit"):
            quality.validate_numeric(dict(report, identity_execution=True, fixed_owner_dw={}))
        report["fixed_owner_dw"]["dw2"][7]["relative_l2"] = .0200001
        with self.assertRaisesRegex(ValueError, "limit=0.02"):
            quality.validate_numeric(report)

    def test_paired_max_and_mfu(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("NumPy timing aggregation runs in the locked CPU image")
        ranks = []
        for rank in range(32):
            forward = 4 if rank == 0 else 2
            backward = 5 if rank == 1 else 1
            series = dict(forward=[forward] * 30, backward=[backward] * 30, complete=[forward + backward] * 30)
            ranks.append(dict(kernel_ms=series, event_ms=series))
        with tempfile.TemporaryDirectory() as directory:
            results = verify.performance(ranks, Path(directory))
            self.assertTrue((Path(directory) / "samples.csv").is_file())
        metrics = results["main_kernel"]
        self.assertEqual((metrics["forward"]["p50_ms"], metrics["backward"]["p50_ms"],
                          metrics["complete"]["p50_ms"]), (4, 5, 7))
        self.assertAlmostEqual(metrics["complete"]["mfu_pct"], 100 * 3 * protocol.FORWARD_PEAK_MS / 7)


if __name__ == "__main__":
    unittest.main()
