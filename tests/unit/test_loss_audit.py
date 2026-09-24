"""The evidence CLI independently checks loss-recovery tables beyond file hashes."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts/run_recovery_study.py"
VERIFIER = ROOT / "scripts/verify_recovery_confirmation.py"


def load_cli(path):
    spec = importlib.util.spec_from_file_location(path.stem + "_loss_audit_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


@pytest.fixture(scope="module")
def recorded_loss_study(tmp_path_factory):
    directory = tmp_path_factory.mktemp("loss-audit-reference")
    fixture = json.loads((ROOT / "tests/fixtures/recovery/verified_fixed_delay.json").read_text())
    config = dict(
        fixture["missions"][0]["config"], seed=1486, dropout_prob=0.25, drift_strength=0.0
    )
    protocol = {
        "schema_version": 1,
        "config": config,
        "target": config["target_mean_variance"],
        "cases": [
            {
                "id": "h06_loss_025",
                "geometry_id": "h06",
                "block": "measurement_loss",
                "stratum": "loss_025",
                "starts": [[18.892069, 10.725427], [14.504445, 1.847951]],
                "config_overrides": {},
            }
        ],
        "methods": ["loss_receipt"],
        "schedules": [
            {
                "id": "fixed_0.05",
                "blocks": ["measurement_loss"],
                "fixed_delay_s": 0.05,
                "acceptance_budget_s": None,
            }
        ],
        "planned_missions": 1,
        "batch_ceiling_s": 60.0,
    }
    path = directory / "protocol.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest())
    sources = [*sorted((ROOT / "src").rglob("*.py")), RUNNER, VERIFIER, ROOT / "pyproject.toml"]
    manifest = {
        source.relative_to(ROOT).as_posix(): hashlib.sha256(source.read_bytes()).hexdigest()
        for source in sources
    }
    (directory / "frozen-source.json").write_text(json.dumps(manifest))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "sys.argv", [str(RUNNER), "--protocol", str(path), "--output", str(directory / "run")]
        )
        load_cli(RUNNER)()
    return directory


@pytest.fixture
def study(recorded_loss_study, tmp_path):
    destination = tmp_path / "study"
    shutil.copytree(recorded_loss_study, destination)
    return destination


def verify(study, monkeypatch):
    output = study / "verification.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            str(VERIFIER),
            "--protocol",
            str(study / "protocol.json"),
            "--results",
            str(study / "run"),
            "--output",
            str(output),
        ],
    )
    load_cli(VERIFIER)()
    return json.loads(output.read_text())


def test_verifier_accepts_a_frozen_loss_receipt_mission(study, monkeypatch):
    evidence = verify(study, monkeypatch)
    assert evidence["passed"] is True
    assert evidence["missions_checked"] == 1
    assert evidence["errors"] == []
    assert evidence["missions"][0]["forecast"]["candidate_tables"] == 10


@pytest.mark.parametrize(
    "tamper,reason",
    [
        ("receipt_weights", "joint Beta receipt weights"),
        ("selected_index", "loss selection/B2-first tie rule"),
        ("conditional_mean", "loss subset covariance"),
    ],
)
def test_verifier_rejects_semantic_tampering_with_coherent_hashes(
    study, monkeypatch, tamper, reason
):
    index_path = study / "run/results.json"
    index = json.loads(index_path.read_text())
    row = index["missions"][0]
    raw_path = study / "run" / row["raw_path"]
    raw = json.loads(gzip.decompress(raw_path.read_bytes()))
    decision = raw["decision_details"][0]
    table = decision["table"]
    if tamper == "receipt_weights":
        table["subset_weights"][0] += 0.05
        table["subset_weights"][3] -= 0.05
    elif tamper == "selected_index":
        wrong = (table["selected_index"] + 1) % len(table["candidates"])
        table["selected_index"] = decision["selected_index"] = wrong
    else:
        candidate = table["candidates"][0]
        candidate["subset_mean_variances"][1] += 0.01
        candidate["expected_mean_variance"] += 0.01 * table["subset_weights"][1]
    raw["decisions"] = [
        {key: value for key, value in record.items() if key != "table"}
        for record in raw["decision_details"]
    ]
    packed = gzip.compress(json.dumps(raw).encode(), mtime=0)
    raw_path.write_bytes(packed)
    row.update(
        raw_sha256=hashlib.sha256(packed).hexdigest(), summary=raw["summary"], status=raw["status"]
    )
    index_path.write_text(json.dumps(index))

    with pytest.raises(SystemExit) as error:
        verify(study, monkeypatch)
    assert error.value.code == 1
    evidence = json.loads((study / "verification.json").read_text())
    assert evidence["passed"] is False
    assert any(reason in finding["reason"] for finding in evidence["errors"])
    assert not any("SHA256" in finding["reason"] for finding in evidence["errors"])
