"""The study CLI rejects invalid freezes and preserves execution evidence."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/run_recovery_study.py"


@pytest.fixture
def study_cli():
    spec = importlib.util.spec_from_file_location("recovery_study_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def freeze(tmp_path, **changes):
    fixture = json.loads((ROOT / "tests/fixtures/recovery/verified_fixed_delay.json").read_text())
    protocol = {
        "schema_version": 1,
        "config": fixture["missions"][0]["config"],
        "cases": [
            {
                "id": "case1",
                "block": "primary",
                "geometry_id": "g1",
                "starts": [[1.5, 3.0], [1.5, 11.0]],
                "config_overrides": {},
            }
        ],
        "methods": ["B2"],
        "schedules": [{"id": "fixed", "blocks": ["primary"], "fixed_delay_s": 0.05}],
        "batch_ceiling_s": 60.0,
        "planned_missions": 1,
        **changes,
    }
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest())
    source = {
        file.relative_to(ROOT).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in [*sorted((ROOT / "src").rglob("*.py")), SCRIPT, ROOT / "pyproject.toml"]
    }
    (tmp_path / "frozen-source.json").write_text(json.dumps(source))
    return path, tmp_path / "output"


def invoke(study_cli, monkeypatch, protocol, output):
    monkeypatch.setattr(
        "sys.argv", [str(SCRIPT), "--protocol", str(protocol), "--output", str(output)]
    )
    study_cli()


def test_cli_rejects_wrong_study_size_before_creating_evidence(tmp_path, monkeypatch, study_cli):
    protocol, output = freeze(tmp_path, planned_missions=2)
    with pytest.raises(ValueError, match="Study size"):
        invoke(study_cli, monkeypatch, protocol, output)
    assert not output.exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": 2},
        {"methods": [], "planned_missions": 0},
        {"methods": ["B2", "B2"], "planned_missions": 2},
        {"batch_ceiling_s": -1},
        {"schedules": [{"id": "../escape", "blocks": ["primary"], "fixed_delay_s": 0.05}]},
        {
            "schedules": [{"id": "fixed", "blocks": ["absent"], "fixed_delay_s": 0.05}],
            "planned_missions": 0,
        },
    ],
)
def test_cli_rejects_invalid_protocol_before_creating_evidence(
    tmp_path, monkeypatch, study_cli, changes
):
    protocol, output = freeze(tmp_path, **changes)
    with pytest.raises(ValueError):
        invoke(study_cli, monkeypatch, protocol, output)
    assert not output.exists()


@pytest.mark.parametrize("source", [{}, {"../outside.py": "0" * 64}])
def test_cli_rejects_incomplete_or_unsafe_source_freeze(tmp_path, monkeypatch, study_cli, source):
    protocol, output = freeze(tmp_path)
    (tmp_path / "frozen-source.json").write_text(json.dumps(source))
    with pytest.raises(ValueError, match="source"):
        invoke(study_cli, monkeypatch, protocol, output)
    assert not output.exists()


def test_cli_retains_finished_mission_but_invalidates_source_drift(
    tmp_path, monkeypatch, study_cli
):
    protocol, output = freeze(tmp_path)
    read_bytes = Path.read_bytes
    count = 0

    def drifting_read(path):
        nonlocal count
        raw = read_bytes(path)
        if path == SCRIPT:
            count += 1
            if count > 1:
                return raw + b"\n# concurrent edit\n"
        return raw

    monkeypatch.setattr(Path, "read_bytes", drifting_read)
    with pytest.raises(ValueError, match="changed"):
        invoke(study_cli, monkeypatch, protocol, output)
    result = json.loads((output / "results.json").read_text())
    assert not result["complete"]
    assert len(result["missions"]) == 1
    assert result["source_verification"]["changed_files"] == ["scripts/run_recovery_study.py"]
    assert (output / result["missions"][0]["raw_path"]).is_file()


def test_cli_retains_stopped_batch_and_identifies_the_unstarted_mission(
    tmp_path, monkeypatch, study_cli
):
    protocol, output = freeze(tmp_path, batch_ceiling_s=1e-30)
    with pytest.raises(TimeoutError):
        invoke(study_cli, monkeypatch, protocol, output)
    result = json.loads((output / "results.json").read_text())
    assert result["complete"] is False
    assert result["missions"] == []
    assert result["active_mission"] == {
        "schedule": "fixed",
        "case_id": "case1",
        "method": "B2",
        "stage": "not_started",
    }
    assert result["source_verification"]["after"] is True


def test_cli_completes_one_serial_mission_without_overwriting_prior_evidence(
    tmp_path, monkeypatch, study_cli
):
    protocol, output = freeze(
        tmp_path,
        schedules=[{"id": "fixed_0.05", "blocks": ["primary"], "fixed_delay_s": 0.05}],
    )
    invoke(study_cli, monkeypatch, protocol, output)
    saved = (output / "results.json").read_bytes()
    result = json.loads(saved)
    assert result["complete"] is True
    assert len(result["missions"]) == 1
    assert "active_mission" not in result
    assert result["hardware"]["mission_concurrency"] == 1
    row = result["missions"][0]
    raw = (output / row["raw_path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row["raw_sha256"]
    mission = json.loads(gzip.decompress(raw))
    assert mission["status"] == "completed"
    assert mission["summary"] == row["summary"]
    with pytest.raises(FileExistsError):
        invoke(study_cli, monkeypatch, protocol, output)
    assert (output / "results.json").read_bytes() == saved


def test_cli_preserves_interruption_context(tmp_path, monkeypatch, study_cli):
    protocol, output = freeze(tmp_path)
    open_path = Path.open

    def interrupt_raw_write(path, mode="r", *args, **kwargs):
        if path.parent == output / "raw" and mode == "xb":
            raise KeyboardInterrupt
        return open_path(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", interrupt_raw_write)
    with pytest.raises(KeyboardInterrupt):
        invoke(study_cli, monkeypatch, protocol, output)
    result = json.loads((output / "results.json").read_text())
    assert result["complete"] is False
    assert result["execution_error"].startswith("KeyboardInterrupt:")
    assert result["active_mission"]["stage"] == "saving"
