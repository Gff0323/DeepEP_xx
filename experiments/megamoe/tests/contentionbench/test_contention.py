"""Host tests, without accelerator libraries or any kernel build."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
try:
    from contentionbench import report, run
finally:
    sys.path.pop(0)


def test_loss_and_placebo():
    results = report.summarize("flow")
    full = results["full32"]
    assert full["tail_delta_us"] == pytest.approx(39.254733)
    assert full["tail_loss"] == pytest.approx(dict(estimate=0.2878634, low=0.2848433, high=0.2912606))
    assert full["lane_loss"]["estimate"] == pytest.approx(0.2830037)
    assert results["split2-wait32"]["tail_delta_us"] == pytest.approx(8.6838)
    assert results["split4-wait32"]["tail_delta_us"] == pytest.approx(3.1117667)
    placebo = results["split2-disjoint"]
    assert placebo["tail_delta_us"] == pytest.approx(-0.0149666667)
    assert placebo["tail_loss"] is None and placebo["lane_loss"] is None


def test_component_controls():
    results = report.summarize("memup")
    assert [round(x["event_p50_us"], 2) for x in results.values()] == [
        513.80,
        558.23,
        515.44,
        515.30,
        550.95,
        566.64,
    ]


def test_csv_digest(tmp_path):
    for suffix in (".csv", ".json"):
        name = "flow" + suffix
        (tmp_path / name).write_bytes((report.DATA / name).read_bytes())
    with (tmp_path / "flow.csv").open("ab") as f:
        f.write(b"0,0")
    with pytest.raises(ValueError, match="CSV digest"):
        report.summarize("flow", tmp_path)


def test_mirror_pair_required():
    modes = run.order_for("flow", 2222)
    report.validate_order(modes, "flow")
    modes[0], modes[1] = modes[1], modes[0]
    with pytest.raises(ValueError, match="mirror"):
        report.validate_order(modes, "flow")


def test_overlap_measures_union_once():
    s = np.zeros((96, 16), dtype=np.int64)
    s[:32, 1] = 50
    s[:32, 6] = 200
    s[32:64:2, 1] = 25
    s[32:64:2, 6] = 75
    s[64::2, 1] = 125
    s[64::2, 6] = 225
    assert report.measure(s, 7) == (150, 200, 150, 150, 100)
    with pytest.raises(ValueError, match="overlap"):
        report.measure(s, report.DISJOINT)


def test_export_drops_unrelated_raw_fields(tmp_path):
    order = run.order_for("memup", 1)
    s = np.zeros((len(order), 96, 16), dtype=np.int64)
    s[:, :, 8] = np.r_[np.arange(32), np.arange(64)]
    s[:, :, 7] = np.asarray(order)[:, None]
    s[:, :32, 1:7] = np.arange(1, 7) * 1000
    for i, mode in enumerate(order):
        if mode:
            stride = 1 if mode == 31 else 2
            s[i, 32::stride, 1] = 2000
            s[i, 32::stride, 6] = 4000
    np.savez(tmp_path / "meas.npz", modes=order, stamp=s, delay=126000, us=np.full(len(order), 10.0))
    (tmp_path / "order.json").write_text(json.dumps(order))
    hashes = {str(key): hashlib.sha256(b"fixture").hexdigest() for key in ["ref", "dx", *set(order)]}
    hashes["extra"] = "do not export"
    for name in ("checks.json", "post.json"):
        (tmp_path / name).write_text(json.dumps(hashes))
    report.export(tmp_path, "memup", tmp_path)
    assert "extra" not in (tmp_path / "memup.json").read_text()
    assert report.summarize("memup", tmp_path)["full32"]["tail_loss"]["estimate"] == 0.0
    (tmp_path / "post.json").write_text("{}")
    with pytest.raises(ValueError, match="pre/post mismatch"):
        report.export(tmp_path, "memup", tmp_path)
