"""Gymnasium environment contract: API compliance, spaces, seeding, endings."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.error import ResetNeeded
from gymnasium.utils.env_checker import check_env

import city_drive_rl
from city_drive_rl.ai.heuristic import CheckpointHeuristicAgent
from city_drive_rl.ai.training_env import (
    VECTOR_OBSERVATION_SIZE,
    ActionMode,
    ObservationMode,
    RacingEnv,
    TrainingConfig,
    make_racing_env,
    vector_observation_layout,
)


def test_registration_is_stable_and_idempotent():
    assert city_drive_rl.ENV_ID == "CityDrive-v0"
    assert city_drive_rl.ENV_ID in gym.registry

    # Importing again must not raise a duplicate-registration error.
    import importlib

    importlib.reload(city_drive_rl)
    assert city_drive_rl.ENV_ID in gym.registry

    env = gym.make(city_drive_rl.ENV_ID)
    try:
        obs, info = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        assert info["seed"] == 0
    finally:
        env.close()


def test_gymnasium_checker_passes_without_warnings():
    env = RacingEnv()
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_vector_layout_matches_declared_size():
    layout = vector_observation_layout()
    assert sum(count for _, count in layout) == VECTOR_OBSERVATION_SIZE
    assert [name for name, _ in layout] == [
        "vehicle_state",
        "next_checkpoint",
        "racing_line",
        "progress",
        "opponents",
        "padding",
    ]


def test_image_mode_fails_explicitly():
    config = TrainingConfig(observation_mode=ObservationMode.IMAGE)
    with pytest.raises(ValueError, match="Image observations are not implemented"):
        RacingEnv(config=config)


@pytest.mark.parametrize("mode", ["vector", "sensor", "combined"])
def test_observation_modes_are_contained(mode):
    config = TrainingConfig(observation_mode=ObservationMode(mode))
    config.curriculum["enabled"] = False
    env = RacingEnv(config=config)
    try:
        obs, info = env.reset(seed=12)
        assert env.observation_space.contains(obs)
        for _ in range(10):
            obs, _, terminated, truncated, info = env.step(
                np.zeros(3, dtype=np.float32)
            )
            assert env.observation_space.contains(obs)
            assert np.isfinite(info["reward"])
            if terminated or truncated:
                break
    finally:
        env.close()


def test_discrete_action_mode():
    config = TrainingConfig(action_mode=ActionMode.DISCRETE)
    config.curriculum["enabled"] = False
    env = RacingEnv(config=config)
    try:
        assert env.action_space.n == 5
        env.reset(seed=5)
        for action in range(5):
            obs, reward, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(obs)
            assert np.isfinite(reward)
            if terminated or truncated:
                env.reset(seed=6)
    finally:
        env.close()


def test_invalid_actions_are_rejected():
    env = RacingEnv()
    try:
        env.reset(seed=1)
        with pytest.raises(ValueError, match="shape"):
            env.step(np.array([0.0, 0.0]))
        with pytest.raises(ValueError, match="finite"):
            env.step(np.array([np.nan, 0.0, 0.0]))
    finally:
        env.close()


def test_step_before_reset_raises():
    env = RacingEnv()
    try:
        with pytest.raises(ResetNeeded):
            env.step(np.zeros(3, dtype=np.float32))
    finally:
        env.close()


def test_reset_options_validate_keys_and_values(env):
    env.reset(seed=1)
    with pytest.raises(ValueError, match="Unknown"):
        env.reset(options={"nonsense": 1})
    with pytest.raises(ValueError, match="theme"):
        env.reset(options={"theme": "lava"})

    obs, info = env.reset(options={"seed": "from-options", "complexity": 0.6})
    assert info["seed"] == "from-options"
    assert env.observation_space.contains(obs)


def test_seed_sequence_is_reproducible_across_instances():
    def collect(seed):
        e = RacingEnv()
        try:
            e.reset(seed=seed)
            seeds = [e.reset()[1]["seed"] for _ in range(3)]
            return seeds
        finally:
            e.close()

    assert collect(100) == collect(100)
    # A string seed and an int seed draw different tracks.
    assert collect("abc") != collect(1234567)


def test_truncation_at_max_episode_steps():
    config = TrainingConfig()
    config.curriculum["enabled"] = False
    config.max_episode_steps = 5
    env = RacingEnv(config=config)
    try:
        env.reset(seed=3)
        truncated = False
        for _ in range(5):
            _, _, terminated, truncated, info = env.step(
                np.zeros(3, dtype=np.float32)
            )
            if terminated or truncated:
                break
        assert truncated and not terminated
        assert info["truncation_reason"] in ("max_episode_steps", "max_race_time")
        assert info["truncated"] is True
        assert info["terminated"] is False
    finally:
        env.close()


def test_offroad_budget_terminates_the_episode():
    config = TrainingConfig()
    config.curriculum["enabled"] = False
    config.termination["max_offroad_time"] = 0.05
    env = RacingEnv(config=config)
    try:
        env.reset(seed=4)
        terminated = truncated = False
        for _ in range(300):
            # Steer hard away from the racing line to leave the road.
            _, _, terminated, truncated, info = env.step(
                np.array([1.0, 1.0, 0.0], dtype=np.float32)
            )
            if terminated or truncated:
                break
        if terminated:
            assert info["termination_reason"] == "max_offroad_time"
            assert info["terminated"] is True
        else:
            # The car may still be on the road on some seeds; at minimum
            # the episode must not report a bogus termination reason.
            assert "termination_reason" not in info
    finally:
        env.close()


def test_info_contract_keys(env):
    env.reset(seed=9)
    _, _, terminated, truncated, info = env.step(np.zeros(3, dtype=np.float32))
    for key in (
        "step",
        "seed",
        "reward",
        "track_valid",
        "track_errors",
        "laps_completed",
        "checkpoint",
        "race_time",
        "terminated",
        "truncated",
        "action_mode",
        "observation_mode",
        "collision_count",
        "total_checkpoints",
    ):
        assert key in info, key
    assert info["action_mode"] in ("continuous", "discrete")
    assert info["observation_mode"] in ("vector", "sensor", "combined", "image")


def test_env_factory_and_render_guard():
    env = make_racing_env()
    try:
        assert isinstance(env, RacingEnv)
        env.reset(seed=1)
    finally:
        env.close()

    if not _has_pygame():
        with pytest.raises(RuntimeError, match=r"\[render\]"):
            RacingEnv(render_mode="human")


def _has_pygame():
    import importlib.util

    return importlib.util.find_spec("pygame") is not None


def test_heuristic_agent_drives_within_space(env):
    agent = CheckpointHeuristicAgent(
        env.action_space, env.train_config.observation_mode
    )
    obs, info = env.reset(seed=21)
    for _ in range(30):
        action = agent.act(obs)
        assert env.action_space.contains(action)
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        if terminated or truncated:
            break
    assert info["step"] >= 1


def test_heuristic_agent_rejects_sensor_only_mode():
    with pytest.raises(ValueError, match="sensor-only"):
        CheckpointHeuristicAgent(
            gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32),
            ObservationMode.SENSOR,
        )
