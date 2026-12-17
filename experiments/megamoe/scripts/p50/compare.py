"""Apply the EP32 performance gate to completed A/A and A/B run pairs."""

import argparse
import math
from pathlib import Path
from statistics import median

from protocol import EP, OUTPUTS, SCOPES, identity, json_bytes, read_json, require


METRICS = tuple((scope, phase, quantile)
                for scope in ("event", "main_kernel")
                for phase in SCOPES
                for quantile in ("p50_ms", "p95_ms"))


def load_run(root):
    summary = read_json(root / "summary.json")
    verified = read_json(root / "perf/verified.json")
    raw = read_json(root / "perf/raw/report.json")
    require(summary["status"] == "passed" and summary["performance_verified"] is True
            and summary["release"]["perf"] is True and verified["passed"] is True
            and raw["passed"] is True,
            f"{root} did not pass performance and device release")
    require(summary["source"] == verified["source"] == raw["source"]
            and verified["config"] == raw["config"] and not raw["config"]["timer"]
            and raw["wheel_sha256"] == verified["wheel_sha256"]
            and summary["performance"] == verified["performance"],
            f"{root} has inconsistent provenance")
    require(summary["run_id"] == root.name, f"{root} has a different run ID")
    ranks = raw["ranks"]
    require([row["rank"] for row in ranks] == list(range(EP)), f"{root} has missing ranks")
    fingerprint = []
    for row in ranks:
        require(set(row["output_sha256"]) == set(row["output_tensor_specs"]) == set(OUTPUTS),
                f"{root} has incomplete tensor evidence")
        fingerprint.append(tuple(row[key] for key in
                                 ("plan_digest", "output_sha256", "output_tensor_specs")))
    source = identity(raw["source"])
    revision = tuple(source.pop(key) for key in ("commit", "tree")) + (raw["wheel_sha256"],)
    return summary["run_id"], revision, (source, raw["config"]), fingerprint, verified["performance"]


def compare(noise_pairs, candidate_pairs):
    require(len(noise_pairs) >= 3 and len(candidate_pairs) >= 3, "Need at least three pairs of each type")
    seen = set()
    control_revision = noise_pairs[0][0][1]
    candidate_revision = candidate_pairs[0][1][1]
    require(control_revision[:2] != candidate_revision[:2], "Expected distinct control and candidate revisions")
    context, outputs = noise_pairs[0][0][2:4]
    ratios = {}
    for role, pairs, expected in (("aa", noise_pairs, control_revision), ("ab", candidate_pairs, candidate_revision)):
        ratios[role] = []
        for left, right in pairs:
            require(left[1] == control_revision and right[1] == expected, f"Unexpected {role} wheel or revision")
            require(left[2:4] == right[2:4] == (context, outputs),
                    f"{left[0]} and {right[0]} differ in input, configuration, physical plan or outputs")
            for run in (left, right):
                require(run[0] not in seen, f"Run {run[0]} is reused across pairs")
                seen.add(run[0])
            changes = {}
            for scope, phase, q in METRICS:
                reference = left[4][scope][phase][q]
                observed = right[4][scope][phase][q]
                require(all(math.isfinite(v) and v > 0.0 for v in (reference, observed)), "Invalid sample statistic")
                changes[scope, phase, q] = observed / reference - 1
            ratios[role].append(changes)

    results = []
    for metric in METRICS:
        uncertainty = max(abs(pair[metric]) for pair in ratios["aa"])
        limit = min(0.01, uncertainty)
        change = median(pair[metric] for pair in ratios["ab"])
        results.append(dict(scope=metric[0], phase=metric[1], quantile=metric[2],
                            baseline_noise_pct=100 * uncertainty, limit_pct=100 * limit,
                            paired_delta_pct=100 * change,
                            passed=uncertainty <= 0.01 + 1e-12 and change <= limit + 1e-12))
    return dict(passed=all(row["passed"] for row in results), model=context[0]["model"],
                control_commit=control_revision[0], candidate_commit=candidate_revision[0],
                aa_pairs=len(noise_pairs), ab_pairs=len(candidate_pairs), metrics=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for switch in ("--aa", "--ab"):
        parser.add_argument(switch, type=Path, nargs=2, action="append", required=True,
                            metavar=("CONTROL_RUN", "SECOND_RUN"))
    args = parser.parse_args()
    result = compare([tuple(map(load_run, pair)) for pair in args.aa],
                     [tuple(map(load_run, pair)) for pair in args.ab])
    print(json_bytes(result).decode().rstrip())
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
