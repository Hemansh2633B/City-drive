"""Race modes: countdown, gate rules, catch-up, training viewer."""

from __future__ import annotations

import numpy as np
import pytest

from city_drive_rl.core.config import load_config
from city_drive_rl.modes.race_modes import (
    AIVsAIMode,
    OneVOneMode,
    RaceMode,
    RaceModeConfig,
    TrainingViewerMode,
    create_race_mode,
)
from city_drive_rl.modes.race_system import RaceManager


def _config(**overrides):
    defaults = dict(mode=RaceMode.ONE_V_ONE, seed=1234, theme="asphalt")
    defaults.update(overrides)
    return RaceModeConfig(**defaults)


@pytest.fixture
def game_config():
    return load_config()


def _run_until_racing(mode, max_steps=500):
    """Step the mode until the countdown finishes; return the last state."""
    state = None
    for _ in range(max_steps):
        state = mode.step(mode.sim_context.dt)
        if state["countdown"] == 0:
            return state
    raise AssertionError("countdown never finished")


def test_countdown_locks_inputs_then_starts(game_config):
    mode = OneVOneMode(_config(), game_config)
    mode.initialize(1234)

    # While the countdown runs, nobody moves.
    first_state = mode.step(mode.sim_context.dt)
    assert first_state["countdown"] > 0
    frozen = [
        np.array(participant["position"], dtype=float)
        for participant in first_state["participants"]
    ]
    for _ in range(60):
        state = mode.step(mode.sim_context.dt)
        for position, participant in zip(frozen, state["participants"]):
            assert np.allclose(position, participant["position"])

    state = _run_until_racing(mode)
    assert state["countdown"] == 0

    # Once racing, the scripted opponents actually drive.
    for _ in range(120):
        state = mode.step(mode.sim_context.dt)
    moved = any(
        not np.allclose(
            np.asarray(state["participants"][i]["position"], dtype=float),
            frozen[i],
        )
        for i in range(len(state["participants"]))
    )
    assert moved, "at least one car must move after the lights go out"


def test_checkpoints_count_forward_crossings_only(game_config):
    """Parking on or reversing over a gate must not increment progress."""
    from city_drive_rl.core.math import vec2
    from city_drive_rl.track.track import Checkpoint

    checkpoint = Checkpoint(
        position=vec2(0.0, 0.0), direction=vec2(1.0, 0.0), width=10.0, index=0
    )
    # Reverse over the gate: not counted.
    assert not checkpoint.crossed_by(vec2(1.0, 0.0), vec2(-1.0, 0.0))
    # Drive through it: counted once.
    assert checkpoint.crossed_by(vec2(-1.0, 0.0), vec2(1.0, 0.0))


def test_race_participants_prime_previous_position_at_start(game_config):
    mode = OneVOneMode(_config(), game_config)
    mode.initialize(77)
    _run_until_racing(mode)
    manager = mode.race_manager
    assert isinstance(manager, RaceManager)
    for participant in manager.participants:
        vehicle = next(
            v for v in mode.vehicles if v.body.id == participant.vehicle_id
        )
        assert participant.previous_position is not None
        assert np.allclose(participant.previous_position, vehicle.state.position)


def test_catchup_adjusts_absolute_base_and_does_not_compound(game_config):
    config = _config(catchup_enabled=True, catchup_strength=0.2, time_trial=False)
    mode = OneVOneMode(config, game_config)
    mode.initialize(99)
    _run_until_racing(mode)

    manager = mode.race_manager
    player = mode.vehicles[0]
    opponent = mode.vehicles[1]

    # Push the player far behind the opponent so catch-up engages.
    player.state.position = np.asarray(opponent.state.position, dtype=float) - np.array(
        [150.0, 0.0]
    )

    # Make the ordering explicit so the player is unambiguously trailing.
    opponent_participant = next(
        p for p in manager.participants if p.vehicle_id == opponent.body.id
    )
    player_participant = next(
        p for p in manager.participants if p.vehicle_id == player.body.id
    )
    opponent_participant.sort_key = (0, 0, -1.0)
    player_participant.sort_key = (0, 0, 0.0)

    manager._apply_catchup()
    boosted = player.config.top_speed
    manager._apply_catchup()
    again = player.config.top_speed
    manager._apply_catchup()
    third = player.config.top_speed

    base_speed, _ = manager._catchup_base[player.body.id]
    assert boosted > base_speed
    # Absolute (not incremental) adjustment: repeated calls stay put.
    assert boosted == pytest.approx(again) == pytest.approx(third)


def test_invalid_generated_track_raises_runtime_error(game_config, monkeypatch):
    from city_drive_rl.track.generator import TrackGenerator

    monkeypatch.setattr(
        TrackGenerator, "_validate_track", lambda self, track: False, raising=True
    )
    mode = OneVOneMode(_config(), game_config)
    with pytest.raises(RuntimeError, match="invalid track"):
        mode.initialize(5)


def test_create_race_mode_factory(game_config):
    one = create_race_mode(RaceMode.ONE_V_ONE, _config(), game_config)
    assert isinstance(one, OneVOneMode)

    ai = AIVsAIMode(_config(mode=RaceMode.ONE_V_ONE), game_config)
    assert isinstance(ai, AIVsAIMode)

    viewer = create_race_mode(
        RaceMode.TRAINING, _config(mode=RaceMode.TRAINING), game_config
    )
    assert isinstance(viewer, TrainingViewerMode)

    with pytest.raises(ValueError, match="Unknown race mode"):
        create_race_mode("not-a-mode", _config(), game_config)


def test_training_viewer_mode_runs_episodes(game_config):
    mode = create_race_mode(
        RaceMode.TRAINING, _config(mode=RaceMode.TRAINING, seed="viewer-seed"),
        game_config,
    )
    mode.initialize("viewer-seed")
    assert mode.race_manager is None
    assert mode.get_result() is None

    state = mode.step(mode.sim_context.dt)
    assert "countdown" in state
    assert "participants" in state

    # Keyboard input flows through as a continuous action.
    mode.set_player_input(throttle=0.5, brake=0.0, steering=0.1)
    for _ in range(20):
        state = mode.step(mode.sim_context.dt)
    assert mode.last_info.get("seed") == "viewer-seed"

    # Auto-restart on episode end keeps the viewer alive.
    mode.env.train_config.max_episode_steps = 1
    mode.step(mode.sim_context.dt)
    assert mode.episode_count >= 1
    mode.env.close()


def test_race_state_reports_finished_result_shape(game_config):
    mode = OneVOneMode(_config(num_laps=1), game_config)
    mode.initialize(4242)
    state = _run_until_racing(mode)
    participant = state["participants"][0]
    for key in (
        "position",
        "lap",
        "total_laps",
        "speed",
        "lap_times",
        "current_lap_time",
        "race_time",
        "checkpoint",
        "is_player",
    ):
        assert key in participant, key
    assert participant["is_player"] in (True, False)
    assert isinstance(participant["lap_times"], list)
