"""Vehicle configuration, presets and physics behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from city_drive_rl.core.config import load_config
from city_drive_rl.core.math import vec2
from city_drive_rl.core.physics import PhysicsMaterial, PhysicsWorld, RigidBody
from city_drive_rl.core.random import DeterministicRNG
from city_drive_rl.vehicles.presets import (
    create_custom_vehicle,
    get_vehicle_preset,
    list_vehicle_presets,
)
from city_drive_rl.vehicles.vehicle import Vehicle, VehicleConfig


def test_presets_registry_and_unknown_lookup():
    names = list_vehicle_presets()
    assert "balanced" in names
    assert len(names) >= 2
    with pytest.raises(ValueError, match="Unknown vehicle preset"):
        get_vehicle_preset("rocket-sled")


def test_get_vehicle_preset_returns_isolated_copy():
    first = get_vehicle_preset("balanced")
    first.top_speed = 999.0
    second = get_vehicle_preset("balanced")
    assert second.top_speed != 999.0


def test_create_custom_vehicle_rejects_unknown_and_invalid_values():
    with pytest.raises(ValueError, match="Unknown vehicle config parameter"):
        create_custom_vehicle(wing_flaps=True)
    with pytest.raises(ValueError, match="top_speed"):
        create_custom_vehicle(top_speed=-5.0)
    with pytest.raises(ValueError, match="drift_factor"):
        create_custom_vehicle(drift_factor=4.0)

    custom = create_custom_vehicle(top_speed=60.0, mass=1400.0)
    assert custom.top_speed == 60.0
    assert custom.mass == 1400.0


def test_vehicle_config_validation():
    config = VehicleConfig()
    config.validate()  # defaults are valid

    bad = VehicleConfig()
    bad.top_speed = 0.0
    with pytest.raises(ValueError, match="top_speed"):
        bad.validate()

    bad = VehicleConfig()
    bad.mass = float("nan")
    with pytest.raises(ValueError, match="mass"):
        bad.validate()


def test_offroad_grip_penalties_are_configured_per_theme():
    config = get_vehicle_preset("balanced")
    for theme in ("asphalt", "desert", "snow", "grassland", "neon", "industrial", "dirt"):
        on_road = config.surface_grip_modifiers[theme]
        off_road = config.surface_grip_modifiers[f"{theme}_offroad"]
        assert 0.0 < off_road < on_road, theme
    # Legacy surface names keep working for direct API users.
    assert config.surface_grip_modifiers["grass"] < config.surface_grip_modifiers["asphalt"]


def _make_vehicle():
    """Build a vehicle on an empty world.

    Input order for ``set_input`` is ``(throttle, brake, steering)``.
    """
    config = load_config()
    sim_rng = DeterministicRNG(4321)
    world = PhysicsWorld(config, sim_rng)
    preset = get_vehicle_preset("balanced")
    body = RigidBody(
        mass=preset.mass,
        width=preset.width,
        height=preset.length,
        material=PhysicsMaterial(friction=1.0, restitution=0.1),
    )
    world.add_body(body)
    vehicle = Vehicle(preset, body, sim_rng)
    vehicle.reset(vec2(0.0, 0.0), 0.0)
    return world, vehicle, body


def test_brake_slows_a_moving_vehicle():
    world, vehicle, body = _make_vehicle()
    body.velocity = vec2(20.0, 0.0)
    for _ in range(30):
        vehicle.set_input(0.0, 1.0, 0.0)  # full brake
        vehicle.apply_forces()
        world.step(0.016)
        vehicle.step(0.016, "asphalt", True)
    assert vehicle.state.speed < 20.0


def test_brake_does_not_reverse_a_stopped_vehicle():
    world, vehicle, body = _make_vehicle()
    for _ in range(30):
        vehicle.set_input(0.0, 1.0, 0.0)  # brake while stationary
        vehicle.apply_forces()
        world.step(0.016)
        vehicle.step(0.016, "asphalt", True)
    # The opposing force must vanish at (near) standstill: no creeping
    # backwards.
    assert vehicle.state.forward_speed >= -0.05
    assert abs(vehicle.state.speed) < 0.5


def test_accelerate_from_rest_gains_speed():
    world, vehicle, body = _make_vehicle()
    for _ in range(60):
        vehicle.set_input(1.0, 0.0, 0.0)  # full throttle
        vehicle.apply_forces()
        world.step(0.016)
        vehicle.step(0.016, "asphalt", True)
    assert vehicle.state.speed > 1.0
    # Speed is capped near the configured top speed (allow generous margin).
    assert vehicle.state.speed < vehicle.config.top_speed * 2.0


def test_offroad_surface_reduces_grip_and_sets_state():
    world, vehicle, body = _make_vehicle()
    vehicle.set_input(1.0, 0.0, 0.0)
    vehicle.step(0.016, "asphalt_offroad", False)
    assert vehicle.state.surface_type == "asphalt_offroad"
    assert vehicle.state.on_road is False
    assert vehicle.state.surface_grip < 1.0


def test_vehicle_reset_zeroes_velocity_and_keeps_name():
    world, vehicle, body = _make_vehicle()
    vehicle.name = "hero"
    body.velocity = vec2(15.0, 4.0)
    vehicle.reset(vec2(3.0, 5.0), 1.0)
    assert np.allclose(body.velocity, vec2(0.0, 0.0))
    assert vehicle.state.speed == 0.0
    assert np.allclose(vehicle.state.position, vec2(3.0, 5.0))
    assert vehicle.name == "hero"
