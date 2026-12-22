"""Fixes to rewards, observations and sensors (``*_version="v2"``)."""

from __future__ import annotations

import numpy as np
import pytest

from city_drive_rl import RacingEnv, TrainingConfig

FULL_THROTTLE = np.array([0.0, 1.0, 0.0], dtype=np.float32)


def make_env(version: str = "v2", **overrides) -> RacingEnv:
    config = TrainingConfig(
        reward_version=version, observation_version=version, **overrides
    )
    config.curriculum["enabled"] = False
    env = RacingEnv(config)
    env.reset(seed=3)
    return env


def drive(env: RacingEnv, steps: int) -> tuple[float, dict]:
    total, info = 0.0, {}
    for _ in range(steps):
        _, reward, terminated, truncated, info = env.step(FULL_THROTTLE)
        total += reward
        if terminated or truncated:
            break
    return total, info


def move_car(env: RacingEnv, offset_right: float = 0.0, turn: float = 0.0) -> None:
    state = env.vehicle.state
    right = np.array([-np.sin(state.angle), np.cos(state.angle)])
    env.vehicle.reset(state.position + offset_right * right, state.angle + turn)


@pytest.mark.parametrize("version, sign", [("v2", -1), ("legacy", 1)])
def test_driving_the_wrong_way(version, sign):
    env = make_env(version)
    move_car(env, turn=np.pi)
    total, info = drive(env, 90)
    assert np.sign(total) == sign  # legacy pays for any forward motion
    if version == "v2":
        assert env.wrong_way_time > 0.0


def test_missing_a_gate_is_not_wrong_way():
    for version, expected in (("v2", False), ("legacy", True)):
        env = make_env(version)
        env.last_checkpoint = len(env.track.checkpoints) - 2  # next gate is behind
        drive(env, 90)
        assert (env.wrong_way_time > 0.0) is expected


def test_no_progress_reward_off_the_road():
    env = make_env()
    move_car(env, offset_right=30.0)
    total, info = drive(env, 120)
    assert not info["on_road"]
    assert total < 0.0


def test_progress_reward_matches_distance_on_the_road():
    env = make_env(rewards={**TrainingConfig().rewards, "speed_bonus_factor": 0.0})
    start = env.vehicle.state.position.copy()
    total, info = drive(env, 60)  # one second from rest, straight and on-road
    assert info["on_road"] and info["checkpoints_crossed"] == 1
    travelled = np.linalg.norm(env.vehicle.state.position - start)
    bonus = TrainingConfig().rewards["checkpoint_bonus"]
    assert total - bonus == pytest.approx(0.1 * travelled, rel=0.02)


def test_checkpoint_fraction_stays_in_bounds_after_a_lap():
    env = make_env()
    env.checkpoints_crossed = 2 * len(env.track.checkpoints) + 1
    observation = env._get_observation()
    assert env.observation_space.contains(observation)
    assert observation[22] == pytest.approx(1 / len(env.track.checkpoints))


def test_racing_line_features_point_ahead():
    observation, _ = make_env().reset(seed=3)
    distance, lateral, speed_limit, _ = observation[17:21]
    assert 5.0 < distance * 50.0 < 12.0
    assert abs(lateral) < 0.3
    assert 0.0 < speed_limit <= 0.45
    # 0.1.0 pointed at a checkpoint-quantised point behind the car.
    legacy, _ = make_env("legacy").reset(seed=3)
    assert legacy[18] < -0.9


def test_sensor_rays_measure_road_edges():
    env = make_env(observation_mode="sensor")
    observation, _ = env.reset(seed=3)
    rays = observation[:16] * 50.0
    half_width = env.track.road_width / 2
    # Rays 4 and 12 point left and right (16 rays evenly from -pi).
    assert rays[4] == pytest.approx(half_width, abs=0.3)
    assert rays[12] == pytest.approx(half_width, abs=0.3)
    assert rays[8] > half_width  # straight ahead

    legacy, _ = make_env("legacy", observation_mode="sensor").reset(seed=3)
    assert np.all(legacy[:16] == 1.0)


@pytest.mark.parametrize("field", ["reward_version", "observation_version"])
def test_unknown_versions_are_rejected(field):
    with pytest.raises(ValueError, match="Unknown"):
        TrainingConfig(**{field: "v1"})
