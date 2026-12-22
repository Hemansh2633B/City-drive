"""
Vehicle Presets and Factory

Predefined vehicle configurations and factory functions.
"""

from __future__ import annotations

from copy import deepcopy

from city_drive_rl.vehicles.vehicle import VehicleConfig

__all__ = [
    "VEHICLE_PRESETS",
    "get_vehicle_preset",
    "list_vehicle_presets",
    "create_custom_vehicle",
]


# Vehicle presets matching the config
VEHICLE_PRESETS: dict[str, VehicleConfig] = {
    "balanced": VehicleConfig(
        top_speed=45.0,
        acceleration=12.0,
        brake_force=18.0,
        steering_sensitivity=3.5,
        grip=1.0,
        mass=1200.0,
        width=2.0,
        length=4.5,
        drift_factor=0.3,
        drag_coefficient=0.32,
        downforce=0.0
    ),
    "speedster": VehicleConfig(
        top_speed=65.0,
        acceleration=15.0,
        brake_force=15.0,
        steering_sensitivity=2.8,
        grip=0.7,
        mass=1000.0,
        width=1.9,
        length=4.3,
        drift_factor=0.5,
        drag_coefficient=0.28,
        downforce=0.0,
        traction_control=0.5
    ),
    "gripper": VehicleConfig(
        top_speed=35.0,
        acceleration=10.0,
        brake_force=22.0,
        steering_sensitivity=4.2,
        grip=1.4,
        mass=1400.0,
        width=2.1,
        length=4.7,
        drift_factor=0.15,
        drag_coefficient=0.38,
        downforce=500.0,
        drive_bias=0.4
    ),
    # Additional presets for variety
    "drift_king": VehicleConfig(
        top_speed=50.0,
        acceleration=14.0,
        brake_force=16.0,
        steering_sensitivity=4.0,
        grip=0.85,
        mass=1100.0,
        width=1.95,
        length=4.4,
        drift_factor=0.7,
        drag_coefficient=0.30,
        downforce=0.0,
        traction_control=0.0,
        rear_grip_bias=1.0,
        stability_assist=0.6
    ),
    "rookie": VehicleConfig(
        top_speed=30.0,
        acceleration=8.0,
        brake_force=20.0,
        steering_sensitivity=3.0,
        grip=1.2,
        mass=1300.0,
        width=2.1,
        length=4.6,
        drift_factor=0.1,
        drag_coefficient=0.35,
        downforce=200.0,
        drive_bias=1.0
    )
}


def get_vehicle_preset(name: str) -> VehicleConfig:
    """
    Return a deep copy of the named vehicle preset.

    Parameters
    ----------
    name:
        One of :func:`list_vehicle_presets`.

    Raises
    ------
    ValueError
        If the preset name is unknown.
    """
    if name not in VEHICLE_PRESETS:
        raise ValueError(f"Unknown vehicle preset: {name}. Available: {list(VEHICLE_PRESETS.keys())}")
    # Never return a shared mutable singleton. Training curricula and race setup
    # tune preset values; mutating the registry compounds those changes across
    # environment resets and makes seeded runs depend on run history.
    return deepcopy(VEHICLE_PRESETS[name])


def list_vehicle_presets() -> list[str]:
    """Return the names of all built-in vehicle presets (registry order)."""
    return list(VEHICLE_PRESETS.keys())


def create_custom_vehicle(**kwargs) -> VehicleConfig:
    """
    Create a custom :class:`VehicleConfig` from keyword arguments.

    Raises
    ------
    ValueError
        For unknown parameter names or invalid values.
    """
    config = VehicleConfig()
    for key, value in kwargs.items():
        if key.startswith("_") or not hasattr(config, key):
            raise ValueError(
                f"Unknown vehicle config parameter: {key!r}. "
                f"Valid parameters: {list(config.__dataclass_fields__)}"
            )
        setattr(config, key, value)
    config.validate()
    return config
