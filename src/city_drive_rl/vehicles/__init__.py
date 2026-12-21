"""Vehicle physics, configuration and built-in presets."""

from city_drive_rl.vehicles.presets import (
    VEHICLE_PRESETS,
    create_custom_vehicle,
    get_vehicle_preset,
    list_vehicle_presets,
)
from city_drive_rl.vehicles.vehicle import Vehicle, VehicleConfig, VehicleState

__all__ = [
    "Vehicle",
    "VehicleConfig",
    "VehicleState",
    "VEHICLE_PRESETS",
    "get_vehicle_preset",
    "list_vehicle_presets",
    "create_custom_vehicle",
]
