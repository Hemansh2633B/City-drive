"""Time trials: cars share the track but never touch, and are timed to the finish."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from city_drive_rl.ai.training_env import TrainingConfig
from city_drive_rl.cli import evaluate
from city_drive_rl.core.config import load_config
from city_drive_rl.core.math import vec2
from city_drive_rl.core.physics import PhysicsWorld, RigidBody
from city_drive_rl.core.random import DeterministicRNG
from city_drive_rl.modes.race_modes import (
    AIVsAIMode,
    OneVFourMode,
    OneVOneMode,
    RaceMode,
    RaceModeConfig,
)
from city_drive_rl.modes.race_system import CarState


@pytest.fixture(scope="module")
def game_config():
    return load_config()


def _mode(game_config, mode_class=AIVsAIMode, **kwargs):
    num_ai = kwargs.pop("num_ai", None)
    config = RaceModeConfig(mode=RaceMode.ONE_V_ONE, seed=3, num_laps=1, **kwargs)
    mode = (
        mode_class(config, game_config)
        if num_ai is None
        else mode_class(config, game_config, num_ai=num_ai)
    )
    mode.initialize(3)
    return mode


def _finish(mode, seconds=120.0):
    for _ in range(int(seconds * 60)):
        mode.step(1 / 60)
        if mode.finished:
            return mode.get_result()
    raise AssertionError("not every car reached the finish")


@pytest.fixture(scope="module")
def field(game_config):
    """A finished five-car time trial."""
    mode = _mode(game_config, num_ai=5)
    return mode, _finish(mode)


@pytest.mark.parametrize("mode_class", [OneVOneMode, OneVFourMode, AIVsAIMode])
def test_every_car_starts_alike(game_config, mode_class):
    mode = _mode(game_config, mode_class)

    assert mode.config.time_trial  # the default
    first = mode.vehicles[0]
    for vehicle in mode.vehicles[1:]:
        assert np.array_equal(vehicle.state.position, first.state.position)
        assert vehicle.state.angle == first.state.angle
        assert vehicle.config.top_speed == first.config.top_speed
        assert vehicle.config.acceleration == first.config.acceleration


def test_cars_are_ranked_by_finish_time_without_contact(field):
    mode, result = field

    standings = result.get_standings()
    assert all(p.state is CarState.FINISHED for p in standings)
    assert [p.race_time for p in standings] == sorted(p.race_time for p in standings)
    assert all(v.state.collision_count == 0 for v in mode.vehicles)


def test_a_cars_time_does_not_depend_on_who_else_is_racing(game_config, field):
    _, five = field

    pair = _finish(_mode(game_config, num_ai=2))

    assert [p.race_time for p in pair.participants] == [
        p.race_time for p in five.participants[:2]
    ]


def test_wheel_to_wheel_racing_can_still_be_chosen(game_config):
    mode = _mode(game_config, num_ai=3, time_trial=False)

    starts = [v.state.position for v in mode.vehicles]
    assert min(np.linalg.norm(a - b) for i, a in enumerate(starts) for b in starts[:i]) > 4.0
    assert len({v.config.top_speed for v in mode.vehicles}) == 3
    assert mode.physics_world.body_contacts


@pytest.mark.parametrize("time_trial", [True, False])
def test_catch_up_is_ignored_in_a_time_trial(game_config, time_trial):
    mode = _mode(game_config, OneVOneMode, catchup_enabled=True, time_trial=time_trial)

    assert mode.race_manager.catchup_enabled == (not time_trial)


def test_ghost_bodies_pass_through_each_other_but_not_walls():
    world = PhysicsWorld(load_config(), DeterministicRNG(1), body_contacts=False)
    cars = [RigidBody(width=4.0, height=2.0, mass=1000.0) for _ in range(2)]
    wall = RigidBody(width=1.0, height=10.0, mass=0.0, position=vec2(2.0, 0.0))
    for body in (*cars, wall):
        world.add_body(body)

    contacts = world.step(1 / 60)

    pairs = {(c.body_a, c.body_b) for c in contacts}
    assert pairs == {(car.id, wall.id) for car in cars}


class _FinishingEnv:
    """Finishes its one lap on the first step, ``race_time`` seconds in."""

    track = SimpleNamespace(num_laps=1)

    def __init__(self, race_time):
        self.race_time = race_time

    def reset(self, seed=None):
        return np.zeros(1), {}

    def step(self, action):
        info = {"laps_completed": 1, "race_time": self.race_time}
        return np.zeros(1), 0.0, True, False, info

    def close(self):
        pass


def test_evaluation_times_each_finished_run(monkeypatch):
    times = iter([50.0, 40.0])
    monkeypatch.setattr(
        evaluate, "make_racing_env", lambda *args, **kwargs: _FinishingEnv(next(times))
    )
    agent = SimpleNamespace(act=lambda obs: None)

    summary = evaluate.evaluate_agent(agent, [1, 2], TrainingConfig(), load_config())

    assert [r["finish_time"] for r in summary["results"]] == [50.0, 40.0]
    assert summary["mean_finish_time"] == 45.0
    assert summary["best_finish_time"] == 40.0
