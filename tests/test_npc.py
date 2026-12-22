"""Scripted opponents: driving, traffic behaviour and race bookkeeping."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from city_drive_rl.ai.npc_ai import AI_PROFILES, AIProfile, create_npc_ai
from city_drive_rl.core.config import load_config
from city_drive_rl.core.physics import CollisionInfo
from city_drive_rl.modes.race_modes import AIVsAIMode, RaceMode, RaceModeConfig
from city_drive_rl.track.geometry import TrackGeometry


@pytest.fixture(scope="module")
def game_config():
    return load_config()


def _race(game_config, num_ai=3, seed=3, **overrides):
    overrides.setdefault("time_trial", False)  # these tests are about traffic
    config = RaceModeConfig(mode=RaceMode.ONE_V_ONE, seed=seed, num_laps=1, **overrides)
    mode = AIVsAIMode(config, game_config, num_ai=num_ai)
    mode.initialize(seed)
    return mode


def _run(mode, seconds):
    for _ in range(int(seconds * 60)):
        mode.step(1 / 60)
        if mode.finished:
            break


def _expert(mode, index=0):
    """A mistake-free expert driving car ``index``, deciding every step."""
    ai = create_npc_ai(
        mode.vehicles[index],
        mode.track,
        AIProfile.EXPERT,
        mode.sim_context.get_rng("test"),
        mode.physics_world,
    )
    ai.profile_config = replace(AI_PROFILES[AIProfile.EXPERT], error_rate=0.0, reaction_time=0.0)
    return ai


def _place(vehicle, geometry, s, lateral=0.0, speed=0.0):
    """Put a car ``s`` metres along the track, heading down it at ``speed``."""
    tangent = geometry.tangent_at(s)
    right = np.array([-tangent[1], tangent[0]])
    position = geometry.point_at(s) + lateral * right
    vehicle.reset(position, float(np.arctan2(tangent[1], tangent[0])))
    vehicle.body.velocity = tangent * speed
    vehicle.state.velocity = tangent * speed
    vehicle.state.speed = vehicle.state.forward_speed = speed


def _lateral(geometry, point):
    return geometry.project(point)[1]


def test_every_ai_car_is_driven(game_config):
    """0.1.0 never drove car 0: each decision went to the following car."""
    mode = _race(game_config)
    assert [ai.vehicle for ai in mode.npc_ais] == mode.vehicles
    start = [v.state.position.copy() for v in mode.vehicles]

    _run(mode, 6.0)  # includes the 3 s countdown

    for vehicle, origin in zip(mode.vehicles, start):
        assert np.linalg.norm(vehicle.state.position - origin) > 10.0


def test_sustained_contact_counts_as_one_collision(game_config, monkeypatch):
    mode = _race(game_config, num_ai=2)
    first, second = (v.body.id for v in mode.vehicles)
    touching = CollisionInfo(
        body_a=first,
        body_b=second,
        normal=np.array([1.0, 0.0]),
        penetration=0.01,
        point=np.zeros(2),
        relative_velocity=np.zeros(2),
    )
    # Contact reported on every substep for 10 steps, a gap, then again.
    reports = [[touching] * 4] * 10 + [[]] + [[touching] * 4] * 5
    monkeypatch.setattr(mode.physics_world, "step", lambda dt: reports.pop(0))

    while reports:
        mode.step(1 / 60)

    assert [v.state.collision_count for v in mode.vehicles] == [2, 2]


@pytest.mark.parametrize(
    "theme, preset",
    [("asphalt", "balanced"), ("snow", "balanced"), ("asphalt", "speedster"),
     ("asphalt", "drift_king")],
)
def test_solo_driver_laps_without_leaving_the_road(game_config, theme, preset):
    mode = _race(game_config, num_ai=2, theme=theme, vehicle_preset=preset)
    # Keep one car so the lap time only reflects its own driving.
    spare = mode.vehicles.pop()
    mode.physics_world.remove_body(spare.body.id)
    mode.race_manager.participants.pop()
    mode.npc_ais = [_expert(mode)]

    _run(mode, 90.0)

    participant = mode.race_manager.participants[0]
    assert participant.current_lap == 1
    assert participant.offroad_time < 0.5


def test_field_of_drivers_finishes_the_race(game_config):
    mode = _race(game_config)

    _run(mode, 90.0)

    assert [p.current_lap for p in mode.race_manager.participants] == [1, 1, 1]
    assert max(v.state.collision_count for v in mode.vehicles) < 30


def test_positions_after_the_flag_follow_the_finishing_order(game_config):
    """Finished cars once tied, so the standings reverted to grid order."""
    mode = _race(game_config)  # car 0 is the slowest driver

    _run(mode, 90.0)

    assert mode.finished
    standings = sorted(mode.race_manager.participants, key=lambda p: p.position)
    assert [p.race_time for p in standings] == sorted(p.race_time for p in standings)
    assert standings[0] is not mode.race_manager.participants[0]


def test_car_off_the_road_does_not_hide_the_one_in_the_way(game_config):
    mode = _race(game_config)
    geometry = TrackGeometry(mode.track)
    me, blocker, bystander = mode.vehicles
    _place(me, geometry, 100.0, speed=25.0)
    _place(blocker, geometry, 110.0)  # stopped, straight ahead
    _place(bystander, geometry, 103.0, lateral=7.0)  # nearer, but off the road
    ai = _expert(mode)

    decision = ai.update(1 / 60, mode.vehicles)

    assert ai.closest_ahead is blocker
    assert decision.target_speed < 12.0


def test_brakes_for_a_second_car_while_passing_one(game_config):
    mode = _race(game_config)
    geometry = TrackGeometry(mode.track)
    me, passed, stopped = mode.vehicles
    _place(me, geometry, 100.0, speed=25.0)
    _place(passed, geometry, 106.0, lateral=3.5, speed=20.0)
    _place(stopped, geometry, 115.0)  # farther away, but in my lane
    ai = _expert(mode)
    ai.overtake_target, ai.overtake_timer = passed, 2.0

    decision = ai.update(1 / 60, mode.vehicles)

    assert ai.closest_ahead is passed
    assert decision.target_speed < 12.0


def test_passes_on_the_free_side(game_config):
    mode = _race(game_config)
    geometry = TrackGeometry(mode.track)
    me, slow, neighbour = mode.vehicles
    _place(me, geometry, 100.0, speed=20.0)
    _place(slow, geometry, 115.0, lateral=-0.3, speed=5.0)
    ai = _expert(mode)

    # With both sides free the driver takes the roomier side, the right ...
    _place(neighbour, geometry, 300.0)
    ai.update(1 / 60, mode.vehicles)
    assert ai.overtake_side == 1

    # ... but not while another car occupies it.
    _place(neighbour, geometry, 110.0, lateral=3.2, speed=5.0)
    ai = _expert(mode)
    decision = ai.update(1 / 60, mode.vehicles)
    assert ai.overtake_side == -1
    assert _lateral(geometry, decision.target_waypoint) < _lateral(geometry, me.state.position)


def test_following_holds_a_lane_on_the_road(game_config):
    """"Stay put" once tracked the car's own drift, walking it off in bends."""
    mode = _race(game_config, num_ai=2)
    geometry = TrackGeometry(mode.track)
    me, leader = mode.vehicles
    # Running wide, behind a car too fast to pass.
    _place(me, geometry, 100.0, lateral=-3.5, speed=20.0)
    _place(leader, geometry, 110.0, lateral=-3.5, speed=60.0)
    ai = _expert(mode)

    for _ in range(60):
        decision = ai.update(1 / 60, mode.vehicles)

    assert _lateral(geometry, decision.target_waypoint) > -3.0


def test_never_steers_into_a_car_alongside(game_config):
    mode = _race(game_config, num_ai=2)
    geometry = TrackGeometry(mode.track)
    me, other = mode.vehicles
    _place(me, geometry, 100.0, lateral=1.0, speed=20.0)
    _place(other, geometry, 99.0, lateral=-1.5, speed=20.0)
    ai = _expert(mode)
    # An expert defends against cars behind, but not against one beside it.
    for _ in range(30):
        decision = ai.update(1 / 60, mode.vehicles)

    assert _lateral(geometry, decision.target_waypoint) >= 1.0


def test_no_braking_while_the_rear_is_sliding(game_config):
    mode = _race(game_config, num_ai=2, vehicle_preset="drift_king")
    me = mode.vehicles[0]
    _place(me, TrackGeometry(mode.track), 100.0, speed=60.0)  # over any limit
    ai = _expert(mode)
    assert ai.update(1 / 60, mode.vehicles).brake > 0.0

    me.state.rear_slip = -0.3

    assert ai.update(1 / 60, mode.vehicles).brake == 0.0

    me.state.on_road = False  # off the road, slowing down comes first
    assert ai.update(1 / 60, mode.vehicles).brake > 0.0


def test_stuck_driver_reverses(game_config):
    mode = _race(game_config, num_ai=2)
    ai = _expert(mode)
    decisions = [ai.update(1 / 60, mode.vehicles) for _ in range(4 * 60)]

    assert not decisions[0].reverse
    assert decisions[-1].reverse and decisions[-1].throttle > 0.0
