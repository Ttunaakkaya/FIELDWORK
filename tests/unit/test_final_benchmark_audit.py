"""Independent native-study audit catches corrupted execution and inference inputs."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import zipfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def modules():
    return tuple(
        load_script(name)
        for name in ("run_final_benchmark", "verify_final_benchmark", "analyze_final_benchmark")
    )


def example(modules, method="native_recovery", delay=0.1):
    runner, _, _ = modules
    profile = runner.make_profile(0, fresh=False, horizon=2, target=0.1)
    profile.update(deadline_ticks=20, sensing_ticks=10, motion_holds=[5, 6])
    raw = json.loads(json.dumps(runner.run_one(profile, method, delay)))
    assert raw["status"] == "completed"
    return profile, raw


@pytest.mark.parametrize(
    "method", ["fixed_route", "monitor_only", "native_adaptive", "native_recovery", "native_always"]
)
def test_independent_oracle_agrees_for_all_native_methods(modules, method):
    profile, raw = example(modules, method)
    report = modules[1].verify_record(raw, profile, method, 0.1)
    assert report["passed"], report["errors"]
    assert report["metrics"]["receipt_count"] == 6
    assert np.isfinite(report["metrics"]["dense_mean_variance"])


@pytest.mark.parametrize(
    "corruption,expected",
    [
        ("receipt_time", "timestamp"),
        ("receipt_position", "pose"),
        ("measurement_value", "keyed noise"),
        ("motion", "predicted_positions"),
        ("yaw", "applied_commands"),
        ("hold", "gate reason"),
        ("forecast", "forecast sample_sites"),
        ("activation", "activation/expiry"),
        ("execution_path", "route activation"),
        ("summary", "terminal GP/RMSE"),
    ],
)
def test_oracle_rejects_corrupted_physics_sensing_planning_or_summary(
    modules, corruption, expected
):
    profile, raw = example(modules)
    if corruption == "receipt_time":
        raw["receipts"][0]["received_ns"] += 1
    elif corruption == "receipt_position":
        raw["receipts"][0]["xy"][0] += 0.1
    elif corruption == "measurement_value":
        raw["receipts"][0]["value"] += 0.1
    elif corruption == "motion":
        raw["motion"][0]["predicted_positions"][0][0] += 0.1
    elif corruption == "yaw":
        raw["motion"][0]["applied_commands"][0][1] = 10.0
    elif corruption == "hold":
        raw["motion"][4]["reason"] = "accepted"
    elif corruption == "forecast":
        raw["decisions"][0]["plan"]["active_forecast"]["sample_sites"][0][0] += 0.2
    elif corruption == "activation":
        raw["decisions"][0]["activation_tick"] += 1
    elif corruption == "execution_path":
        raw["motion"][0]["paths"][0][1][0] += 0.01
    elif corruption == "summary":
        raw["summary"]["map_rmse"] += 0.1
    report = modules[1].verify_record(raw, profile, "native_recovery", 0.1)
    assert not report["passed"]
    assert any(expected in message for message in report["errors"]), report["errors"]


@pytest.mark.parametrize("delay", [1.95, 2.1, 10.0])
def test_rejected_and_expired_outputs_do_not_change_executed_paths(modules, delay):
    profile, raw = example(modules, delay=delay)
    report = modules[1].verify_record(raw, profile, "native_recovery", delay)
    assert report["passed"], report["errors"]
    assert raw["summary"]["activated_plans"] == 0


def test_valid_failed_prefix_is_a_miss_but_missing_prefix_fails_integrity(modules):
    profile, raw = example(modules)
    raw["status"], raw["failure"] = "failed", "Recorded solver failure"
    raw["motion"] = raw["motion"][:10]
    raw["receipts"] = raw["receipts"][:4]
    raw["beliefs"] = raw["beliefs"][:2]
    raw["summary"] = {"target_met": False}
    raw["decisions"][1].update(outcome="pending", delivered_tick=None)
    report = modules[1].verify_record(raw, profile, "native_recovery", 0.1)
    assert report["passed"], report["errors"]
    assert not report["metrics"]["target_met"]
    del raw["motion"]
    broken = modules[1].verify_record(raw, profile, "native_recovery", 0.1)
    assert not broken["passed"]
    assert "unverifiable prefix" in broken["errors"][-1]


def test_same_receipts_do_not_override_a_different_frozen_profile(modules):
    profile, raw = example(modules, "fixed_route")
    profile = deepcopy(profile)
    profile["target"] *= 2
    report = modules[1].verify_record(raw, profile, "fixed_route", 0.1)
    assert not report["passed"]
    assert "profile differs from frozen case" in report["errors"]


def test_study_plan_rejects_duplicate_methods_and_geometries(modules):
    runner, verifier, _ = modules
    p = runner.make_profile(0, fresh=True, horizon=2)
    protocol = {
        "methods": ["native_recovery", "native_adaptive"],
        "profiles": [p],
        "schedules": [{"name": "measured", "case_count": 1, "fixed_delay_s": None}],
        "scenarios": {"early_hold": [5], "late_hold": [10]},
    }
    assert len(verifier.expected_jobs(protocol)) == 4
    protocol["methods"].append("native_recovery")
    with pytest.raises(ValueError, match="Duplicate"):
        verifier.expected_jobs(protocol)
    protocol["methods"].pop()
    protocol["profiles"].append(p)
    with pytest.raises(ValueError, match="Duplicate"):
        verifier.expected_jobs(protocol)


def test_paired_bootstrap_uses_geometry_not_dependent_strata(modules):
    analyzer = modules[2]
    rows = []
    for geometry, effect in (("g1", 1), ("g2", -1)):
        for scenario in ("early_hold", "late_hold"):
            for method in ("native_recovery", "native_adaptive"):
                success = (method == "native_recovery") == (effect == 1)
                rows.append(
                    {
                        "case_id": geometry,
                        "scenario": scenario,
                        "method": method,
                        "metrics": {"target_met": success},
                    }
                )
    report = analyzer.paired_comparison(
        rows, "native_recovery", "native_adaptive", {"seed": 3, "replicates": 10000}
    )
    assert report["cases"] == 4 and report["geometry_clusters"] == 2
    assert report["success_rate_difference"] == 0
    assert len(report["gained"]) == len(report["lost"]) == 2
    assert report["cluster_bootstrap"]["interval"] == [-1, 1]


def test_warning_uses_delivered_monitor_stream_and_separates_initial(modules):
    runner, verifier, analyzer = modules
    profile = runner.make_profile(0, fresh=False, horizon=2, target=0.1)
    profile.update(deadline_ticks=20, sensing_ticks=10)
    raw = json.loads(json.dumps(runner.run_one(profile, "monitor_only", 0.11)))
    audit = verifier.verify_record(raw, profile, "monitor_only", 0.11)
    assert audit["passed"], audit["errors"]
    assert audit["warning_events"][0]["available_time_s"] == 0.2
    row = {
        "method": "monitor_only",
        "case_id": profile["case_id"],
        "scenario": "nominal",
        "metrics": audit["metrics"],
        "warning_events": audit["warning_events"],
    }
    protocol = {
        "profiles": [profile],
        "scenarios": {"nominal": []},
        "bootstrap": {"seed": 4, "replicates": 100},
    }
    report = analyzer.warning_analysis([row], protocol)
    assert report["cases"][0]["first_warning_bucket"] == "initial"
    assert report["cases"][0]["lead_time_s"] == 1.8


def test_posterior_oracle_has_correct_one_sample_latent_noise_semantics(modules):
    profile = {"signal_variance": 2.0, "length_scale": 1.0, "noise_variance": 0.5}
    mean, variance = modules[1].gp_prediction([[0, 0]], [[0, 0]], [3], profile)
    assert mean[0] == pytest.approx(6 / (2.5 + 2e-10))
    assert variance[0] == pytest.approx(2 - 4 / (2.5 + 2e-10))


def miniature_study(modules, tmp_path, monkeypatch):
    """Small raw mission with a complete real provenance envelope."""
    verifier = modules[1]
    monkeypatch.setattr(verifier, "ROOT", tmp_path)
    profile, raw = example(modules, "fixed_route")
    development = tmp_path / "development"
    development.mkdir()
    values = [profile["target"]] * 12
    dev_rows = [{"method": "native_adaptive", "summary": {"mean_variance": v}} for v in values]
    (development / "results.json").write_text(json.dumps(dev_rows))
    calibration = {
        "target": profile["target"],
        "horizon": 2,
        "values": values,
        "source_unchanged": True,
        "cases": 12,
        "results_sha256": verifier.digest(development / "results.json"),
    }
    (development / "calibration.json").write_text(json.dumps(calibration))
    files = [
        "scripts/run_final_benchmark.py",
        "scripts/verify_final_benchmark.py",
        "scripts/analyze_final_benchmark.py",
        "pyproject.toml",
        "uv.lock",
        "src/example.py",
    ]
    hashes = {}
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("# frozen test source\n")
        hashes[name] = verifier.digest(path)
    protocol = {
        "schema_version": 1,
        "status": "frozen",
        "target": profile["target"],
        "calibration_path": "development",
        "calibration_sha256": verifier.digest(development / "calibration.json"),
        "source_hashes": hashes,
        "methods": ["fixed_route"],
        "profiles": [profile],
        "schedules": [{"name": "fixed", "case_count": 1, "fixed_delay_s": 0.1}],
        "scenarios": {"hold": profile["motion_holds"]},
    }
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol))
    sha = verifier.digest(protocol_path)
    protocol_path.with_suffix(".sha256").write_text(sha)
    with zipfile.ZipFile(tmp_path / "source_snapshot.zip", "w") as archive:
        for name in hashes:
            archive.write(tmp_path / name, name)
    run = tmp_path / "run"
    (run / "raw").mkdir(parents=True)
    raw_path = run / "raw" / "mission.json.gz"
    with gzip.open(raw_path, "wt") as stream:
        json.dump(raw, stream)
    row = {
        "id": f"fixed--{profile['case_id']}--hold--fixed_route",
        "case_id": profile["case_id"],
        "method": "fixed_route",
        "scenario": "hold",
        "schedule": "fixed",
        "status": "completed",
        "summary": raw["summary"],
        "raw": "raw/mission.json.gz",
        "sha256": verifier.digest(raw_path),
    }
    results = {"protocol_sha256": sha, "source_unchanged": True, "rows": [row]}
    (run / "results.json").write_text(json.dumps(results))
    (run / "environment.json").write_text(json.dumps({"protocol_sha256": sha}))
    (run / "progress.jsonl").write_text(json.dumps(row) + "\n")
    return verifier, protocol_path, run


@pytest.mark.parametrize(
    "corruption", [None, "missing", "duplicate", "hash", "source", "extra_raw", "quantile"]
)
def test_complete_study_envelope_detects_missing_duplicate_and_changed_evidence(
    modules, tmp_path, monkeypatch, corruption
):
    verifier, protocol_path, run = miniature_study(modules, tmp_path, monkeypatch)
    results_path = run / "results.json"
    results = json.loads(results_path.read_text())
    if corruption == "missing":
        results["rows"] = []
    elif corruption == "duplicate":
        results["rows"].append(results["rows"][0])
    elif corruption == "hash":
        results["rows"][0]["sha256"] = hashlib.sha256(b"unrelated").hexdigest()
    elif corruption == "source":
        (tmp_path / "src/example.py").write_text("# changed\n")
    elif corruption == "extra_raw":
        (run / "raw/extra.json.gz").write_bytes(b"unlisted")
    elif corruption == "quantile":
        calibration_path = tmp_path / "development/calibration.json"
        calibration = json.loads(calibration_path.read_text())
        calibration["target"] += 0.1
        calibration_path.write_text(json.dumps(calibration))
    results_path.write_text(json.dumps(results))
    report = verifier.verify_study(protocol_path, run)
    assert report["passed"] == (corruption is None), report
    if corruption == "missing":
        assert any("Missing execution" in e for e in report["errors"])
    if corruption == "duplicate":
        assert any("Duplicate execution" in e for e in report["errors"])


def test_secondary_success_cannot_rescue_failed_primary_or_integrity(modules):
    analyzer = modules[2]
    profiles = [
        {"case_id": f"g{i}", "deadline_ticks": 20, "sensing_ticks": 10, "gate": {"dt": 0.1}}
        for i in range(2)
    ]
    protocol = {
        "scope": "test",
        "target": 0.2,
        "limits": [],
        "profiles": profiles,
        "methods": ["native_adaptive", "native_recovery", "native_always"],
        "schedules": [{"name": "measured"}],
        "scenarios": {"early_hold": [5]},
        "primary": {
            "method": "native_recovery",
            "comparator": "native_adaptive",
            "schedule": "measured",
            "scenarios": ["early_hold"],
            "minimum_effect": 0.1,
            "lower_95_interval_must_exceed": 0.0,
        },
        "bootstrap": {"seed": 3, "replicates": 100},
    }
    rows = [
        {
            "case_id": p["case_id"],
            "scenario": "early_hold",
            "schedule": "measured",
            "method": method,
            "passed": True,
            "warning_events": [],
            "metrics": {"status": "completed", "target_met": method == "native_always"},
        }
        for p in profiles
        for method in protocol["methods"]
    ]
    verification = {
        "passed": True,
        "expected_executions": 6,
        "observed_executions": 6,
        "audited_executions": rows,
    }
    analysis = analyzer.analyze(protocol, verification)
    assert not analysis["primary_gate"]["passed"]
    assert analysis["primary_comparison"]["success_rate_difference"] == 0
    for row in rows:
        row["metrics"]["target_met"] = row["method"] == "native_recovery"
    verification["passed"] = False
    analysis = analyzer.analyze(protocol, verification)
    assert analysis["primary_comparison"]["success_rate_difference"] == 1
    assert not analysis["primary_gate"]["passed"]
