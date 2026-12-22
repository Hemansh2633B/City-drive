"""``TrainingConfig.legacy()`` must reproduce city-drive-rl 0.1.0."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from city_drive_rl import ActionMode, RacingEnv, TrainingConfig
from city_drive_rl.vehicles.presets import VEHICLE_PRESETS
from city_drive_rl.vehicles.vehicle import VehicleConfig

DATA = Path(__file__).parent / "data"
# Recorded from the 0.1.0 release by scripts/record_golden_trajectories.py.
GOLDEN = json.loads((DATA / "golden_v0_1_0.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("run", GOLDEN["runs"], ids=lambda run: run["name"])
def test_legacy_config_reproduces_0_1_0(run):
    env = RacingEnv(TrainingConfig.legacy(**run["overrides"]))
    observation, _ = env.reset(seed=run["seed"])
    expected = {sample["step"]: sample for sample in run["samples"]}
    np.testing.assert_allclose(observation, expected[0]["obs"], atol=1e-6)

    continuous = env.train_config.action_mode is ActionMode.CONTINUOUS
    for step, action in enumerate(run["actions"], start=1):
        if continuous:
            action = np.array(action, dtype=np.float32)
        observation, reward, terminated, truncated, info = env.step(action)
        sample = expected.get(step)
        if sample is None:
            assert not (terminated or truncated), f"episode ended early at step {step}"
            continue
        np.testing.assert_allclose(observation, sample["obs"], atol=1e-5)
        np.testing.assert_allclose(info["position"], sample["position"], atol=1e-6)
        assert info["angle"] == pytest.approx(sample["angle"], abs=1e-6)
        assert reward == pytest.approx(sample["reward"], abs=1e-6)
        assert info["reward"] == pytest.approx(sample["episode_reward"], abs=1e-6)
        assert info["checkpoint"] == sample["checkpoint"]
        assert info["offroad_time"] == pytest.approx(sample["offroad_time"], abs=1e-9)
        assert (terminated, truncated) == (sample["terminated"], sample["truncated"])
    env.close()


def test_presets_keep_their_0_1_0_values():
    recorded = json.loads((DATA / "presets_v0_1_0.json").read_text(encoding="utf-8"))
    current = {name: dataclasses.asdict(cfg) for name, cfg in VEHICLE_PRESETS.items()}
    current["__default__"] = dataclasses.asdict(VehicleConfig())
    assert current.keys() == recorded.keys()
    for name, values in recorded.items():
        assert {key: current[name][key] for key in values} == values, name


def test_legacy_factory():
    config = TrainingConfig.legacy(action_mode="discrete", max_episode_steps=50)
    for name in ("dynamics", "reward_version", "observation_version"):
        assert getattr(config, name) == "legacy"
        assert getattr(TrainingConfig(), name) == "v2"
    assert config.action_mode is ActionMode.DISCRETE
    assert config.max_episode_steps == 50
    assert TrainingConfig.legacy(dynamics="v2").dynamics == "v2"


@pytest.mark.parametrize("field, value", [("dynamics", "v3"), ("vehicle_preset", "tank")])
def test_unknown_vehicle_settings_are_rejected(field, value):
    with pytest.raises(ValueError, match="Unknown"):
        TrainingConfig(**{field: value})


def test_dynamics_setting_reaches_the_vehicle():
    for dynamics in ("v2", "legacy"):
        env = RacingEnv(TrainingConfig(dynamics=dynamics, vehicle_preset="gripper"))
        _, info = env.reset(seed=5)
        assert env.vehicle.dynamics == info["dynamics"] == dynamics
        assert env.vehicle.config.length == VEHICLE_PRESETS["gripper"].length
        env.close()
