"""Measurable properties of the v2 vehicle dynamics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from city_drive_rl.core.config import load_config
from city_drive_rl.core.math import vec2
from city_drive_rl.core.physics import PhysicsWorld
from city_drive_rl.core.random import DeterministicRNG
from city_drive_rl.vehicles.dynamics import (
    GRAVITY,
    axle_loads,
    countersteer_allowance,
    load_factor,
    max_steer_angle,
    tire_curve,
)
from city_drive_rl.vehicles.presets import get_vehicle_preset, list_vehicle_presets
from city_drive_rl.vehicles.vehicle import (
    Vehicle,
    VehicleConfig,
    create_vehicle_body,
)

DT = 1.0 / 60.0


class Car:
    """One vehicle on an empty world."""

    def __init__(self, preset="balanced", speed=0.0, surface="asphalt", config=None):
        self.world = PhysicsWorld(load_config(), DeterministicRNG(1))
        self.config = config or get_vehicle_preset(preset)
        self.body = create_vehicle_body(self.config)
        self.world.add_body(self.body)
        self.vehicle = Vehicle(self.config, self.body, DeterministicRNG(2))
        self.vehicle.reset(vec2(0.0, 0.0), 0.0)
        self.body.velocity = vec2(speed, 0.0)
        self.surface = surface
        self.vehicle.step(DT, surface, True)

    @property
    def state(self):
        return self.vehicle.state

    def step(self, throttle=0.0, brake=0.0, steering=0.0, reverse=False, steps=1):
        for _ in range(steps):
            self.vehicle.set_input(throttle, brake, steering, reverse=reverse)
            self.vehicle.apply_forces(DT)
            self.world.step(DT)
            self.vehicle.step(DT, self.surface, True)
        return self.state


def turn_radius(preset: str, speed: float, config=None, steering=1.0) -> float:
    """Steady-state radius while holding ``speed`` with constant steering."""
    car = Car(preset, speed=speed, config=config)
    for _ in range(240):
        car.step(throttle=1.0 if car.state.speed < speed else 0.0, steering=steering)
    return car.state.speed / abs(car.state.angular_velocity)


def braking_distance(preset: str, speed: float = 30.0, surface: str = "asphalt") -> float:
    car = Car(preset, speed=speed, surface=surface)
    start = car.body.position[0]
    for _ in range(1200):
        if car.step(brake=1.0).speed < 0.3:
            break
    return float(car.body.position[0] - start)


def time_to_speed(preset: str, target: float = 27.8) -> float:
    car = Car(preset)
    for step in range(1, 3000):
        if car.step(throttle=1.0).speed >= target:
            return step * DT
    raise AssertionError(f"{preset} never reached {target} m/s")


def test_mirrored_steering_gives_mirrored_trajectories():
    left, right = Car(), Car()
    for i in range(300):
        steering = math.sin(i / 20.0)
        left.step(throttle=0.7, steering=steering)
        right.step(throttle=0.7, steering=-steering)
    assert left.body.position[0] == right.body.position[0]
    assert left.body.position[1] == -right.body.position[1]
    assert left.body.angle == -right.body.angle


def test_steering_does_not_rotate_a_stationary_car():
    car = Car()
    car.step(steering=1.0, steps=120)
    assert car.body.angle == 0.0
    np.testing.assert_array_equal(car.body.position, [0.0, 0.0])


def test_braking_never_reverses_but_reverse_gear_does():
    car = Car()
    car.step(brake=1.0, steps=60)
    assert car.state.forward_speed == 0.0

    car.step(throttle=1.0, reverse=True, steps=180)
    assert car.state.forward_speed < -3.0
    assert car.state.forward_speed > -10.0  # capped near REVERSE_TOP_SPEED


def test_positive_steering_turns_towards_the_right_vector():
    car = Car(speed=10.0)
    car.step(throttle=0.3, steering=1.0, steps=30)
    # "right" is the heading rotated by +90 degrees, i.e. +y for heading 0.
    assert car.body.angle > 0.0
    assert car.body.position[1] > 0.0


def test_low_speed_turn_matches_kinematic_radius():
    car = Car(speed=4.0)
    for _ in range(240):
        car.step(throttle=0.5 if car.state.speed < 4.0 else 0.0, steering=0.5)
    wheelbase = car.config.effective_wheelbase
    delta = car.state.steering_angle
    rear_radius = wheelbase / math.tan(delta)
    expected = math.hypot(rear_radius, wheelbase / 2.0)
    measured = car.state.speed / abs(car.state.angular_velocity)
    assert measured == pytest.approx(expected, rel=0.05)


@pytest.mark.parametrize("speed", [10.0, 20.0, 30.0, 40.0])
def test_lateral_acceleration_is_limited_by_tyre_grip(speed):
    config = get_vehicle_preset("balanced")
    radius = turn_radius("balanced", speed)
    lateral = speed**2 / radius
    limit = config.tire_mu * config.rear_grip_bias * config.grip * GRAVITY
    assert lateral <= limit * 1.1


def test_turning_radius_grows_with_speed():
    radii = [turn_radius("balanced", v) for v in (8.0, 16.0, 24.0, 32.0)]
    assert radii == sorted(radii)
    assert radii[0] < 12.0
    assert radii[2] < 60.0  # tight enough for the generated tracks


def test_grip_orders_cornering_between_presets():
    radius = {p: turn_radius(p, 25.0) for p in ("gripper", "balanced", "speedster")}
    assert radius["gripper"] < radius["balanced"] < radius["speedster"]


def test_presets_differ_in_braking_and_acceleration():
    stop = {p: braking_distance(p) for p in list_vehicle_presets()}
    assert stop["gripper"] < stop["balanced"] < stop["speedster"]
    accel = {p: time_to_speed(p) for p in list_vehicle_presets()}
    assert max(accel, key=accel.get) == "rookie"
    assert accel["drift_king"] < accel["gripper"]


def test_low_grip_surfaces_lengthen_braking():
    assert braking_distance("balanced", surface="snow") > 1.8 * braking_distance("balanced")


def test_downforce_tightens_high_speed_cornering():
    plain = get_vehicle_preset("gripper")
    plain.downforce = 0.0
    winged = get_vehicle_preset("gripper")
    winged.downforce = 6000.0
    assert turn_radius("gripper", 30.0, config=winged) < turn_radius(
        "gripper", 30.0, config=plain
    )


def test_braking_reduces_cornering_force():
    """Friction ellipse: less lateral force is available while braking hard."""

    def lateral_acceleration(brake):
        car = Car(speed=25.0)
        state = car.step(steering=1.0, brake=brake, steps=18)
        return abs(state.speed * state.angular_velocity)

    assert lateral_acceleration(1.0) < 0.9 * lateral_acceleration(0.0)


def test_full_braking_and_cornering_stays_controlled():
    car = Car(speed=30.0)
    car.step(brake=1.0, steering=0.6, steps=90)
    assert abs(car.state.slip_angle) < 0.5


@pytest.mark.parametrize("preset", list_vehicle_presets())
@pytest.mark.parametrize("surface", ["asphalt", "asphalt_offroad"])
def test_braking_while_steering_neither_reverses_the_turn_nor_spins(preset, surface):
    """Full right lock under braking once turned cars left, or spun them."""
    pedals = [(0.0, 0.3), (0.0, 0.6), (0.0, 1.0), (0.3, 1.0), (1.0, 1.0)]
    for speed in (10.0, 25.0, 40.0):
        for throttle, brake in pedals:
            case = (speed, throttle, brake)
            car = Car(preset, speed=speed, surface=surface)
            turned, last = 0.0, car.state.angle
            for _ in range(180):
                state = car.step(throttle=throttle, brake=brake, steering=1.0)
                assert state.angular_velocity > -0.1, case
                if preset != "drift_king" and state.speed > 3.0:
                    assert abs(state.slip_angle) < 0.4, case
                turned += math.remainder(state.angle - last, math.tau)
                last = state.angle
            assert turned > 0.05, case


@pytest.mark.parametrize("preset", list_vehicle_presets())
def test_random_inputs_stay_finite_and_the_car_settles(preset):
    car = Car(preset)
    rng = np.random.default_rng(0)
    for step in range(1800):
        if step % 10 == 0:
            inputs = (
                float(rng.uniform(0, 1)),
                float(rng.uniform(0, 1)) if rng.random() < 0.2 else 0.0,
                float(rng.uniform(-1, 1)),
            )
        state = car.step(*inputs)
        assert np.isfinite(car.body.position).all()
        assert abs(state.angular_velocity) < 3.0
    car.step(steps=300)
    assert abs(car.state.lateral_speed) < 0.5
    assert abs(car.state.angular_velocity) < 0.05


def test_tire_curve_peaks_at_optimal_slip():
    samples = [tire_curve(s / 10.0, 0.3) for s in range(0, 41)]
    assert samples[0] == 0.0
    assert max(samples) == tire_curve(1.0, 0.3) == 1.0
    assert samples[:11] == sorted(samples[:11])
    assert samples[10:] == sorted(samples[10:], reverse=True)
    assert tire_curve(5.0, 0.7) < tire_curve(5.0, 0.1)


def test_load_transfer_and_load_sensitivity():
    front, rear = axle_loads(1000.0, 0.0, 0.0, 0.5, 2.5)
    assert front == pytest.approx(rear)
    front_braking, rear_braking = axle_loads(1000.0, 0.0, -8.0, 0.5, 2.5)
    assert front_braking > front
    assert front_braking + rear_braking == pytest.approx(1000.0 * GRAVITY)
    assert load_factor(2000.0, 1000.0, 0.1) == pytest.approx(0.9)
    assert load_factor(500.0, 1000.0, 0.1) == 1.0


def test_steering_lock_limits_low_speed_and_grip_limits_high_speed():
    config = get_vehicle_preset("balanced")
    assert max_steer_angle(config, 2.0, 1.35, 0.08) == config.steering_lock
    assert max_steer_angle(config, 40.0, 1.35, 0.08) < 0.1


@pytest.mark.parametrize(
    "field, value",
    [
        ("tire_mu", 0.0),
        ("cg_height", -0.1),
        ("drive_bias", 1.5),
        ("brake_bias_offset", 0.9),
        ("load_sensitivity", float("nan")),
        ("traction_control", 2.0),
        ("rear_grip_bias", 0.0),
        ("wheelbase", -1.0),
        ("steering_time", 0.0),
    ],
)
def test_new_parameters_are_validated(field, value):
    config = VehicleConfig(**{field: value})
    with pytest.raises(ValueError, match=field):
        config.validate()


def test_body_is_oriented_along_the_heading():
    config = get_vehicle_preset("balanced")
    body = create_vehicle_body(config)
    assert body.width == config.length and body.height == config.width
    legacy = create_vehicle_body(config, "legacy")
    assert legacy.width == config.width


def test_unknown_dynamics_model_is_rejected():
    config = get_vehicle_preset("balanced")
    with pytest.raises(ValueError, match="Unknown dynamics model"):
        Vehicle(config, create_vehicle_body(config), DeterministicRNG(0), dynamics="v3")


def test_countersteer_allowance_only_when_steering_into_a_slide():
    # Sliding with the direction of travel left of the nose.
    assert countersteer_allowance(-1.0, -0.5, 0.08) == pytest.approx(0.42)
    assert countersteer_allowance(1.0, -0.5, 0.08) == 0.0
    assert countersteer_allowance(0.0, -0.5, 0.08) == 0.0
    assert countersteer_allowance(1.0, 0.05, 0.08) == 0.0  # gripping


def test_ordinary_cornering_keeps_the_speed_limited_steering():
    car = Car("balanced", speed=10.0)
    for _ in range(120):
        car.step(throttle=1.0 if car.state.speed < 10.0 else 0.0, steering=1.0)

    lateral_mu = car.config.tire_mu * car.config.peak_lateral_force
    limit = max_steer_angle(car.config, car.state.speed, lateral_mu, car.config.optimal_slip_angle)
    assert car.state.steering_angle == pytest.approx(limit, abs=0.005)


def test_full_countersteer_can_catch_a_slide():
    """The speed-limited steering range widens enough to follow a slide."""
    car = Car("balanced", speed=25.0)
    grip_limited = max_steer_angle(
        car.config, 25.0, car.config.tire_mu * car.config.peak_lateral_force,
        car.config.optimal_slip_angle,
    )
    car.body.velocity = vec2(25.0 * math.cos(-0.5), 25.0 * math.sin(-0.5))
    car.vehicle.step(DT, car.surface, True)

    for _ in range(10):
        car.step(steering=-1.0)

    assert car.state.steering_angle < -2.0 * grip_limited


def test_stability_assist_defaults_to_drift_recovery():
    assert VehicleConfig(drift_recovery=1.5).effective_stability_assist == 1.5
    assert VehicleConfig(stability_assist=0.2).effective_stability_assist == 0.2


def test_stability_assist_brings_a_slide_back_faster():
    def remaining_slip(assist):
        config = get_vehicle_preset("balanced")
        config.stability_assist = assist
        car = Car(config=config, speed=25.0)
        car.body.velocity = vec2(25.0 * math.cos(-0.4), 25.0 * math.sin(-0.4))
        car.vehicle.step(DT, car.surface, True)
        car.step(steps=30)
        return abs(car.state.slip_angle)

    assert remaining_slip(2.0) < 0.8 * remaining_slip(0.0)
