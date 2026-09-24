"""Private error replay uses shared truth and only each method's own receipts."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pytest

from attain_sampling.eval import replanning_fields
from attain_sampling.gp.exact import ExactGP
from attain_sampling.sim.mapping_config import MappingConfig
from attain_sampling.sim.matched_field import MatchedGPField
from attain_sampling.sim.replanning_pilot import query_grid


def _episodes() -> list[dict]:
    config = MappingConfig(robot_count=1, model="usv_curvature", duration_s=10.0, grid_shape=(3, 2))
    common = {"tick": 0, "position": [12.0, 12.0], "received": True}
    first = {
        "id": "first",
        "config": {"mapping": asdict(config)},
        "status": "completed",
        "terminal_tick": 20,
        "receipts": [common, {"tick": 10, "position": [20.0, 12.0], "received": True}],
    }
    second = {
        "id": "second",
        "config": {"mapping": asdict(config)},
        "status": "completed",
        "terminal_tick": 20,
        "receipts": [common, {"tick": 10, "position": [30.0, 16.0], "received": False}],
    }
    return [first, second]


def _small_grids(monkeypatch) -> None:
    def grid(config, shape=None):
        return query_grid(
            config, None if shape is None else ((4, 3) if shape == (20, 14) else (5, 4))
        )

    monkeypatch.setattr(replanning_fields, "query_grid", grid)


def test_shared_field_tick_noise_and_own_observation_reconstruction(tmp_path, monkeypatch) -> None:
    _small_grids(monkeypatch)
    episodes = _episodes()
    result = replanning_fields.evaluate_paired_episodes(episodes, tmp_path / "replay", 121, 212)
    observations = json.loads((tmp_path / "replay/observations.json").read_text())
    first, second = observations["first"], observations["second"]
    assert first[0]["matched_latent"] == second[0]["matched_latent"]
    assert first[0]["matched_measurement"] == second[0]["matched_measurement"]
    assert first[1]["noise"] == second[1]["noise"]
    assert first[1]["position"] != second[1]["position"]
    assert result["episodes"]["first"]["samples_received"] == 2
    assert result["episodes"]["second"]["samples_received"] == 1
    own_gp = ExactGP(noise_variance=0.15**2)
    own_gp.update(np.array([second[0]["position"]]), np.array([second[0]["matched_measurement"]]))
    own_mean = own_gp.predict(query_grid(MappingConfig(grid_shape=(3, 2))), variance="latent").mean
    with np.load(tmp_path / "replay/evaluation_arrays.npz") as arrays:
        np.testing.assert_allclose(arrays["episode_1_primary_matched_mean"], own_mean)
    field = MatchedGPField.load(tmp_path / "replay/field.npz")
    assert field.latent(np.array([first[0]["position"]]))[0] == pytest.approx(
        first[0]["matched_latent"]
    )
    assert set(result["episodes"]["first"]["threshold_success"]) == {"0.50", "0.55", "0.60"}
    assert result["world_setup_s"] > 0
    with pytest.raises(FileExistsError):
        replanning_fields.evaluate_paired_episodes(episodes, tmp_path / "replay", 121, 212)


def test_partial_mission_never_claims_threshold_success(tmp_path, monkeypatch) -> None:
    _small_grids(monkeypatch)
    episodes = _episodes()[:1]
    episodes[0].update(status="failed", terminal_tick=10)
    result = replanning_fields.evaluate_paired_episodes(episodes, tmp_path / "replay", 121, 212)
    assert not result["episodes"]["first"]["at_original_deadline"]
    assert all(v is None for v in result["episodes"]["first"]["threshold_success"].values())


def test_logged_revisits_retain_exact_latent_values_with_new_noise(tmp_path, monkeypatch) -> None:
    _small_grids(monkeypatch)
    episodes = _episodes()[:1]
    episodes[0]["receipts"][1]["position"] = episodes[0]["receipts"][0]["position"].copy()
    replanning_fields.evaluate_paired_episodes(episodes, tmp_path / "replay", 122, 213)
    observations = json.loads((tmp_path / "replay/observations.json").read_text())["first"]
    assert observations[0]["matched_latent"] == observations[1]["matched_latent"]
    assert observations[0]["mismatch_latent"] == observations[1]["mismatch_latent"]
    assert observations[0]["noise"] != observations[1]["noise"]


def test_incoherent_geometry_is_rejected_before_output(tmp_path) -> None:
    episodes = _episodes()
    episodes[1]["config"]["mapping"]["length_scale"] = 12.0
    with pytest.raises(ValueError, match="share geometry"):
        replanning_fields.evaluate_paired_episodes(episodes, tmp_path / "replay", 121, 212)
    assert not (tmp_path / "replay").exists()
