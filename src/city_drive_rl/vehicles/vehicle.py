"""
2D top-down vehicle physics.

A deterministic vehicle model driven by :class:`VehicleConfig`, layered on
top of :mod:`city_drive_rl.core.physics`.  Two dynamics models are available:

* ``"v2"`` (default) — the two-axle tyre model in
  :mod:`city_drive_rl.vehicles.dynamics`.
* ``"legacy"`` — the exact 0.1.0 force model, kept so that 0.1.0 results can
  be reproduced.  It has known defects (asymmetric yaw response and almost
  no cornering ability at speed); do not use it for new work.

Per simulation step the caller drives the vehicle in three phases:

1. :meth:`Vehicle.set_input` — record driver inputs (clamped, validated).
2. :meth:`Vehicle.apply_forces` — compute tyre/engine/steering forces from
   the current state and accumulate them on the physics body.
3. :meth:`Vehicle.step` — after the physics world has integrated, sync the
   body transform back into :class:`VehicleState` and update timers/stats.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from city_drive_rl.core.math import (
    Vec2,
    clamp,
    vec2,
    vec2_dot,
    vec2_length,
    vec2_mul,
    vec2_zero,
)
from city_drive_rl.core.physics import PhysicsMaterial, RigidBody
from city_drive_rl.core.random import DeterministicRNG
from city_drive_rl.vehicles.dynamics import compute_forces

__all__ = [
    "DYNAMICS_MODELS",
    "DYNAMICS_VERSION",
    "VehicleConfig",
    "VehicleState",
    "Vehicle",
    "create_vehicle_body",
]

#: Supported values of ``Vehicle(dynamics=...)``.
DYNAMICS_MODELS: tuple[str, ...] = ("v2", "legacy")
#: Bumped whenever the default dynamics change trajectories.
DYNAMICS_VERSION = 2
#: Highest speed (m/s) reachable in reverse with ``set_input(reverse=True)``.
REVERSE_TOP_SPEED = 8.0


@dataclass
class VehicleConfig:
    """
    Tunable vehicle parameters.

    All speeds are m/s, accelerations m/s², distances metres, angles
    radians.  :meth:`validate` checks the invariants the physics model
    relies on; :class:`Vehicle` calls it on construction.

    Attributes
    ----------
    top_speed: float
        Characteristic top speed used for the engine torque curve and
        steering speed-sensitivity (m/s).
    acceleration: float
        Peak engine acceleration at full throttle (m/s²).
    brake_force: float
        Peak braking deceleration (m/s²).
    reverse_acceleration: float
        Reverse acceleration (m/s²).
    steering_sensitivity: float
        Yaw-torque scale of the steering controller (N·m per unit input).
    steering_lock: float
        Maximum steering angle (rad).
    grip: float
        Multiplier on lateral grip.
    mass: float
        Vehicle mass (kg).
    width, length: float
        Body box dimensions (m).
    drift_factor: float
        How quickly lateral grip is lost past the optimal slip angle
        (``0`` = keeps grip, ``1`` = loses it quickly).
    drift_recovery: float
        Strength of the counter-steer assistance while drifting.
    drag_coefficient: float
        Aerodynamic drag coefficient.
    downforce: float
        Downforce in newtons at ``top_speed``; adds speed-dependent grip.
    optimal_slip_angle: float
        Slip angle (rad) at which lateral force peaks.
    peak_lateral_force: float
        Multiplier on the peak lateral (tyre) force.
    has_boost, boost_power, boost_duration, boost_cooldown:
        Optional nitro system (disabled unless ``has_boost``).
    surface_grip_modifiers: dict
        Grip multiplier per surface name.  Off-road surfaces use the
        ``"<theme>_offroad"`` keys (e.g. ``"asphalt_offroad"``).

    The remaining parameters are only used by the ``"v2"`` dynamics:

    wheelbase: float | None
        Distance between the axles (m); ``None`` uses ``0.6 * length``.
    cg_height: float
        Centre-of-gravity height (m), which sets longitudinal load transfer.
    drive_bias: float
        Share of engine force at the front axle (``0`` rear-, ``1``
        front-wheel drive).
    brake_bias_offset: float
        Extra front share of braking on top of the load-proportional split.
    tire_mu: float
        Lateral friction coefficient at ``grip == peak_lateral_force == 1``.
    load_sensitivity: float
        Fractional grip-per-newton loss when an axle carries twice its static
        load.
    steering_time: float | None
        Steering actuator time constant (s); ``None`` derives it from
        ``steering_sensitivity`` (higher sensitivity responds faster).
    rear_grip_bias: float
        Rear-axle grip relative to the front; above ``1`` the car understeers
        and self-aligns when sliding.
    traction_control: float
        Fraction of rear engine force removed while the rear tyres slide
        (``0`` disables traction control).
    stability_assist: float | None
        Strength of the v2 yaw stability assist; ``None`` uses
        ``drift_recovery``.
    """

    # Performance
    top_speed: float = 45.0
    acceleration: float = 12.0
    brake_force: float = 18.0
    reverse_acceleration: float = 5.0

    # Handling
    steering_sensitivity: float = 3.5
    steering_lock: float = 0.6
    grip: float = 1.0
    mass: float = 1200.0
    width: float = 2.0
    length: float = 4.5

    # Drift/slide
    drift_factor: float = 0.3
    drift_recovery: float = 2.0

    # Aerodynamics
    drag_coefficient: float = 0.32
    downforce: float = 0.0

    # Tire model
    optimal_slip_angle: float = 0.08
    peak_lateral_force: float = 1.0

    # Boost/nitro
    has_boost: bool = False
    boost_power: float = 1.5
    boost_duration: float = 3.0
    boost_cooldown: float = 10.0

    # v2 dynamics
    wheelbase: float | None = None
    cg_height: float = 0.5
    drive_bias: float = 0.0
    brake_bias_offset: float = 0.15
    tire_mu: float = 1.35
    load_sensitivity: float = 0.08
    steering_time: float | None = None
    rear_grip_bias: float = 1.1
    traction_control: float = 1.0
    stability_assist: float | None = None

    # Surface modifiers (multipliers)
    surface_grip_modifiers: dict[str, float] = field(
        default_factory=lambda: {
            "asphalt": 1.0,
            "desert": 0.85,
            "snow": 0.4,
            "grassland": 0.9,
            "neon": 1.1,
            "industrial": 1.0,
            "dirt": 0.7,
            "grass": 0.3,
            "sand": 0.25,
            "ice": 0.15,
            # Off-road grip per track theme (used when leaving the road).
            "asphalt_offroad": 0.3,
            "desert_offroad": 0.25,
            "snow_offroad": 0.15,
            "grassland_offroad": 0.35,
            "neon_offroad": 0.2,
            "industrial_offroad": 0.3,
            "dirt_offroad": 0.5,
        }
    )

    @property
    def effective_wheelbase(self) -> float:
        """Wheelbase used by the v2 dynamics (m)."""
        return self.wheelbase if self.wheelbase is not None else 0.6 * self.length

    @property
    def effective_stability_assist(self) -> float:
        """Yaw stability assist strength used by the v2 dynamics."""
        return self.stability_assist if self.stability_assist is not None else self.drift_recovery

    @property
    def effective_steering_time(self) -> float:
        """Steering actuator time constant used by the v2 dynamics (s)."""
        if self.steering_time is not None:
            return self.steering_time
        return 0.35 / max(self.steering_sensitivity, 0.1)

    def validate(self) -> None:
        """
        Check parameter invariants.

        Raises
        ------
        ValueError
            If any parameter is non-finite or out of its valid range.
        """
        def _positive(name: str, value: float) -> None:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{name} must be a number, got {value!r}.")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and > 0, got {value!r}.")

        _positive("top_speed", self.top_speed)
        _positive("acceleration", self.acceleration)
        _positive("brake_force", self.brake_force)
        _positive("mass", self.mass)
        _positive("width", self.width)
        _positive("length", self.length)
        _positive("optimal_slip_angle", self.optimal_slip_angle)
        if not math.isfinite(self.steering_lock) or self.steering_lock <= 0:
            raise ValueError(f"steering_lock must be finite and > 0, got {self.steering_lock!r}.")
        if not math.isfinite(self.grip) or self.grip <= 0:
            raise ValueError(f"grip must be finite and > 0, got {self.grip!r}.")
        if not math.isfinite(self.reverse_acceleration) or self.reverse_acceleration < 0:
            raise ValueError(
                "reverse_acceleration must be finite and >= 0, "
                f"got {self.reverse_acceleration!r}."
            )
        if not 0.0 <= self.drift_factor <= 1.0:
            raise ValueError(f"drift_factor must be in [0, 1], got {self.drift_factor!r}.")
        if not math.isfinite(self.drift_recovery) or self.drift_recovery < 0:
            raise ValueError(
                f"drift_recovery must be finite and >= 0, got {self.drift_recovery!r}."
            )
        if not math.isfinite(self.drag_coefficient) or self.drag_coefficient < 0:
            raise ValueError(
                f"drag_coefficient must be finite and >= 0, got {self.drag_coefficient!r}."
            )
        if not math.isfinite(self.downforce) or self.downforce < 0:
            raise ValueError(f"downforce must be finite and >= 0, got {self.downforce!r}.")
        if not math.isfinite(self.peak_lateral_force) or self.peak_lateral_force <= 0:
            raise ValueError(
                "peak_lateral_force must be finite and > 0, "
                f"got {self.peak_lateral_force!r}."
            )
        _positive("tire_mu", self.tire_mu)
        _positive("rear_grip_bias", self.rear_grip_bias)
        for name, value in (("wheelbase", self.wheelbase), ("steering_time", self.steering_time)):
            if value is not None:
                _positive(name, value)
        assist = self.stability_assist
        if assist is not None and (not math.isfinite(assist) or assist < 0):
            raise ValueError(f"stability_assist must be finite and >= 0, got {assist!r}.")
        for name, value, high in (
            ("cg_height", self.cg_height, 5.0),
            ("drive_bias", self.drive_bias, 1.0),
            ("brake_bias_offset", self.brake_bias_offset, 0.5),
            ("load_sensitivity", self.load_sensitivity, 1.0),
            ("traction_control", self.traction_control, 1.0),
        ):
            if not math.isfinite(value) or not 0.0 <= value <= high:
                raise ValueError(f"{name} must be in [0, {high}], got {value!r}.")
        for name, value in self.surface_grip_modifiers.items():
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(
                    f"surface_grip_modifiers[{name!r}] must be finite and > 0, got {value!r}."
                )


@dataclass
class VehicleState:
    """Snapshot of the observable vehicle state (updated each :meth:`Vehicle.step`)."""

    # Transform
    position: Vec2 = field(default_factory=vec2_zero)
    angle: float = 0.0

    # Velocity
    velocity: Vec2 = field(default_factory=vec2_zero)
    angular_velocity: float = 0.0
    local_velocity: Vec2 = field(default_factory=vec2_zero)
    speed: float = 0.0
    forward_speed: float = 0.0
    lateral_speed: float = 0.0

    # Slip
    slip_angle: float = 0.0
    is_drifting: bool = False
    drift_intensity: float = 0.0

    # Surface
    surface_type: str = "asphalt"
    surface_grip: float = 1.0
    on_road: bool = True

    # Inputs
    throttle: float = 0.0
    brake: float = 0.0
    steering: float = 0.0
    boost_active: bool = False
    boost_timer: float = 0.0
    boost_cooldown_timer: float = 0.0
    reverse: bool = False

    # v2 dynamics diagnostics
    steering_angle: float = 0.0
    front_slip: float = 0.0
    rear_slip: float = 0.0
    longitudinal_accel: float = 0.0
    lateral_accel: float = 0.0

    # Physics body reference
    body_id: int = -1

    # Identity
    name: str = ""

    # Cumulative stats
    distance_traveled: float = 0.0
    max_speed_reached: float = 0.0
    collision_count: int = 0
    offroad_time: float = 0.0


class Vehicle:
    """
    Deterministic vehicle controller.

    Parameters
    ----------
    config:
        Vehicle parameters; validated on construction.
    body:
        Rigid body the vehicle drives (mass/size should match ``config``).
    rng:
        Deterministic RNG reserved for scripted-AI randomness that may be
        drawn through the vehicle; the core dynamics are deterministic and
        do not use it.
    dynamics:
        ``"v2"`` (default) or ``"legacy"``; see the module docstring.

    Lifecycle
    ---------
    ``reset(position, angle)`` → loop of ``set_input`` → ``apply_forces``
    → *(world step)* → ``step(dt, surface, on_road)``.
    """

    def __init__(
        self,
        config: VehicleConfig,
        body: RigidBody,
        rng: DeterministicRNG,
        dynamics: str = "v2",
    ):
        if not isinstance(config, VehicleConfig):
            raise TypeError(f"config must be a VehicleConfig, got {type(config).__name__}.")
        if dynamics not in DYNAMICS_MODELS:
            raise ValueError(
                f"Unknown dynamics model {dynamics!r}. Supported: {list(DYNAMICS_MODELS)}"
            )
        config.validate()
        self.dynamics = dynamics
        self.config = config
        self.body = body
        self.rng = rng
        self.state = VehicleState()
        self.state.body_id = body.id

        self._max_steer_angle = config.steering_lock
        self._wheelbase = config.length * 0.85
        self._track_width = config.width * 0.9
        self._last_slip_angle = 0.0

    def reset(self, position: Vec2, angle: float) -> None:
        """Reset body and state to a spawn pose (velocity zeroed, name kept)."""
        if not np.isfinite(angle):
            raise ValueError(f"angle must be finite, got {angle}")
        position = np.asarray(position, dtype=np.float64)
        if position.shape != (2,) or not np.all(np.isfinite(position)):
            raise ValueError(f"position must be a finite (2,) vector, got {position!r}")

        self.body.position = position.copy()
        self.body.angle = float(angle)
        self.body.velocity = vec2_zero()
        self.body.angular_velocity = 0.0
        self.body.force = vec2_zero()
        self.body.torque = 0.0
        self.body._corners_dirty = True

        old_name = self.state.name
        self.state = VehicleState()
        self.state.body_id = self.body.id
        self.state.position = position.copy()
        self.state.angle = float(angle)
        self.state.name = old_name
        self._last_slip_angle = 0.0

    def set_input(
        self,
        throttle: float,
        brake: float,
        steering: float,
        boost: bool = False,
        *,
        reverse: bool = False,
    ) -> None:
        """
        Record driver inputs, clamped to valid ranges.

        ``throttle``/``brake`` are clamped to ``[0, 1]``, ``steering`` to
        ``[-1, 1]``.  Non-finite values raise ``ValueError`` instead of
        silently corrupting the simulation.

        Boost is only activated when ``config.has_boost`` and the cooldown
        has elapsed.  With ``reverse=True`` (v2 dynamics only) the throttle
        drives backwards; braking never reverses the car.
        """
        for name, value in (("throttle", throttle), ("brake", brake), ("steering", steering)):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"{name} must be a number, got {type(value).__name__}.")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}.")
        self.state.throttle = clamp(float(throttle), 0.0, 1.0)
        self.state.brake = clamp(float(brake), 0.0, 1.0)
        self.state.steering = clamp(float(steering), -1.0, 1.0)
        self.state.reverse = bool(reverse)

        if boost and self.config.has_boost and self.state.boost_cooldown_timer <= 0:
            self.state.boost_active = True
            self.state.boost_timer = self.config.boost_duration
            self.state.boost_cooldown_timer = self.config.boost_cooldown

    def apply_forces(self, dt: float = 1.0 / 60.0) -> None:
        """
        Compute and accumulate engine, brake, tyre and steering forces on
        the physics body from the current :class:`VehicleState`.

        Call this *before* :meth:`PhysicsWorld.step` so the forces act over
        the upcoming timestep.  Forces are cleared by the world at the end
        of its step.  ``dt`` (the upcoming step) is used by the v2 model.
        """
        if self.dynamics == "legacy":
            self._apply_legacy_forces()
        else:
            self._apply_v2_forces(dt)

    def _apply_v2_forces(self, dt: float) -> None:
        state = self.state
        config = self.config
        forward = vec2(math.cos(state.angle), math.sin(state.angle))
        right = vec2(-forward[1], forward[0])

        throttle = 0.0 if state.reverse else state.throttle
        result = compute_forces(
            config,
            vx=float(state.forward_speed),
            vy=float(state.lateral_speed),
            yaw_rate=float(state.angular_velocity),
            steer_angle=state.steering_angle,
            accel_long=state.longitudinal_accel,
            throttle=throttle,
            brake=state.brake,
            steering=state.steering,
            boost_active=state.boost_active,
            surface_grip=state.surface_grip,
            on_road=state.on_road,
            inertia=self.body.inertia,
            dt=dt,
            previous_rear_slip=state.rear_slip,
        )
        force_forward = result.force_forward
        if state.reverse and state.throttle > 0.01 and state.forward_speed > -REVERSE_TOP_SPEED:
            force_forward -= config.reverse_acceleration * config.mass * state.throttle
        state.steering_angle = result.steer_angle
        state.front_slip = result.front_slip
        state.rear_slip = result.rear_slip
        self.body.apply_force(
            vec2(
                force_forward * forward[0] + result.force_right * right[0],
                force_forward * forward[1] + result.force_right * right[1],
            )
        )
        self.body.torque += result.yaw_torque

    def _apply_legacy_forces(self) -> None:
        """The 0.1.0 force model, unchanged."""
        state = self.state
        config = self.config

        forward = vec2(np.cos(state.angle), np.sin(state.angle))
        right = vec2(-forward[1], forward[0])

        speed = state.speed
        forward_speed = state.forward_speed
        effective_grip = config.grip * state.surface_grip

        # Speed-dependent downforce (N at top speed) increases grip.
        if config.downforce > 0 and config.top_speed > 0:
            speed_ratio = clamp(speed / config.top_speed, 0.0, 1.0)
            downforce_n = config.downforce * speed_ratio * speed_ratio
            effective_grip *= 1.0 + downforce_n / (config.mass * 9.81)

        # --- Longitudinal forces -------------------------------------------------
        engine_force = 0.0
        if state.throttle > 0.01:
            speed_ratio = speed / config.top_speed
            torque_curve = max(0.3, 1.0 - speed_ratio * 0.5)
            boost_mult = config.boost_power if state.boost_active else 1.0
            engine_force = (
                config.acceleration * config.mass * state.throttle * torque_curve * boost_mult
            )

        brake_force = 0.0
        if state.brake > 0.01 and abs(forward_speed) > 0.05:
            # Braking always opposes the direction of travel; a stationary
            # car experiences no brake force (there are no slopes to hold on).
            magnitude = config.brake_force * config.mass * state.brake
            brake_force = -magnitude if forward_speed > 0 else magnitude

        reverse_force = 0.0
        if state.throttle > 0.01 and forward_speed < 1.0:
            reverse_force = -config.reverse_acceleration * config.mass * state.throttle

        drag_force = 0.0
        if speed > 0:
            drag_force = (
                -0.5
                * 1.225
                * config.drag_coefficient
                * (config.width * config.length * 0.8)
                * speed
                * speed
            )

        rolling_resistance = 0.0
        if abs(forward_speed) >= 0.5:
            rolling_resistance = -config.mass * 9.81 * 0.015 * (
                1.0 if forward_speed >= 0 else -1.0
            )

        total_longitudinal = (
            engine_force + brake_force + reverse_force + drag_force + rolling_resistance
        )
        self.body.apply_force(vec2_mul(forward, total_longitudinal))

        # --- Lateral (tyre) forces ----------------------------------------------
        if abs(forward_speed) > 0.1:
            slip = state.slip_angle
            optimal_slip = config.optimal_slip_angle * effective_grip
            peak_force = (
                config.peak_lateral_force * effective_grip * config.mass * 9.81
            )

            if abs(slip) < optimal_slip:
                lateral_force_mag = peak_force * (abs(slip) / optimal_slip)
            else:
                # Past the peak the tyre slides; drift_factor controls how
                # quickly grip is lost while sliding.
                excess = abs(slip) - optimal_slip
                drop = min(1.0, excess / (optimal_slip * 2.0))
                grip_loss = 0.5 * (0.5 + config.drift_factor)
                lateral_force_mag = peak_force * (1.0 - drop * grip_loss)

            lateral_force_mag *= -1.0 if slip > 0 else 1.0
            self.body.apply_force(vec2_mul(right, lateral_force_mag))

            # Yaw torque from pneumatic trail (force applied behind the CoM).
            pneumatic_trail = config.length * 0.1
            yaw_torque = lateral_force_mag * pneumatic_trail * (1.0 if slip > 0 else -1.0)
            self.body.torque += yaw_torque

        # --- Steering ------------------------------------------------------------
        target_steer = state.steering * self._max_steer_angle
        speed_factor = clamp(1.0 - speed / config.top_speed, 0.3, 1.0)
        target_steer *= speed_factor

        max_steer_torque = config.mass * config.steering_sensitivity * effective_grip
        steer_torque = target_steer * max_steer_torque
        steer_damping = -self.body.angular_velocity * config.mass * 0.5
        self.body.torque += steer_torque + steer_damping

        # --- Drift recovery (counter-steer assistance) ---------------------------
        if state.is_drifting:
            counter_steer = (
                -np.sign(state.slip_angle) * state.drift_intensity * 0.5
            )
            drift_recovery_torque = counter_steer * max_steer_torque * config.drift_recovery
            self.body.torque += drift_recovery_torque

    def step(
        self,
        dt: float,
        surface_type: str = "asphalt",
        on_road: bool = True,
        surface_grip: float | None = None,
    ) -> VehicleState:
        """
        Sync the body into the vehicle state and update derived quantities.

        Called after the physics world has integrated for ``dt`` seconds.
        Updates the kinematic state, surface info, timers, cumulative
        statistics, slip angle and drift flags.  Tyre/engine forces for the
        *next* step are computed by :meth:`apply_forces`.

        Parameters
        ----------
        dt:
            Timestep in seconds (must be > 0).
        surface_type:
            Name of the surface under the vehicle (keys of
            ``config.surface_grip_modifiers``).
        on_road:
            Whether the vehicle is on the prepared road surface.
        surface_grip:
            Grip multiplier overriding the table lookup for ``surface_type``
            (used to blend grip smoothly across the road edge).

        Returns
        -------
        VehicleState
            The updated state (also stored on ``self.state``).
        """
        if not isinstance(dt, (int, float)) or isinstance(dt, bool) or dt <= 0:
            raise ValueError(f"dt must be a positive number of seconds, got {dt!r}.")

        # Sync from physics body
        self.state.position = self.body.position.copy()
        self.state.angle = self.body.angle
        self.state.velocity = self.body.velocity.copy()
        self.state.angular_velocity = self.body.angular_velocity

        forward = vec2(np.cos(self.body.angle), np.sin(self.body.angle))
        right = vec2(-forward[1], forward[0])

        previous_forward = self.state.forward_speed
        previous_lateral = self.state.lateral_speed
        self.state.forward_speed = vec2_dot(self.body.velocity, forward)
        self.state.lateral_speed = vec2_dot(self.body.velocity, right)
        self.state.local_velocity = vec2(self.state.forward_speed, self.state.lateral_speed)
        self.state.speed = vec2_length(self.body.velocity)

        # Surface info
        self.state.surface_type = surface_type
        self.state.on_road = bool(on_road)
        self.state.surface_grip = (
            self.config.surface_grip_modifiers.get(surface_type, 1.0)
            if surface_grip is None
            else float(surface_grip)
        )
        # Body-frame accelerations (used for load transfer and observations).
        self.state.longitudinal_accel = float(
            self.state.forward_speed - previous_forward
        ) / dt - float(self.state.angular_velocity * self.state.lateral_speed)
        self.state.lateral_accel = float(
            self.state.lateral_speed - previous_lateral
        ) / dt + float(self.state.angular_velocity * self.state.forward_speed)
        if not on_road:
            self.state.offroad_time += dt

        # Cumulative statistics
        self.state.distance_traveled += self.state.speed * dt
        self.state.max_speed_reached = max(self.state.max_speed_reached, self.state.speed)

        # Boost timers
        if self.state.boost_active:
            self.state.boost_timer -= dt
            if self.state.boost_timer <= 0:
                self.state.boost_active = False
        if self.state.boost_cooldown_timer > 0:
            self.state.boost_cooldown_timer -= dt

        # Slip angle
        if abs(self.state.forward_speed) > 0.5:
            self.state.slip_angle = math.atan2(
                self.state.lateral_speed, abs(self.state.forward_speed)
            )
        else:
            self.state.slip_angle = 0.0

        # Drift detection
        optimal_slip = self.config.optimal_slip_angle * self.state.surface_grip
        if self.dynamics == "legacy":
            drift_slip = self.state.slip_angle
        else:
            # A drift is the rear tyres sliding past their peak.
            optimal_slip = self.config.optimal_slip_angle * min(
                max(self.config.grip * self.state.surface_grip, 0.3), 1.5
            )
            drift_slip = self.state.rear_slip if self.state.speed > 3.0 else 0.0
        if abs(drift_slip) > optimal_slip * 1.5:
            self.state.is_drifting = True
            self.state.drift_intensity = min(1.0, abs(drift_slip) / (optimal_slip * 3.0))
        else:
            self.state.is_drifting = False
            self.state.drift_intensity *= 0.95

        self._last_slip_angle = self.state.slip_angle
        return self.state

    def get_observation(self) -> dict[str, Any]:
        """
        Return a dictionary snapshot of the current vehicle state.

        Useful for scripted agents and debugging; the Gymnasium environment
        builds its own numeric observation vectors.
        """
        forward = vec2(np.cos(self.state.angle), np.sin(self.state.angle))
        right = vec2(-forward[1], forward[0])
        state = self.state
        return {
            "position": state.position.copy(),
            "angle": state.angle,
            "velocity": state.velocity.copy(),
            "angular_velocity": state.angular_velocity,
            "speed": state.speed,
            "forward_speed": state.forward_speed,
            "lateral_speed": state.lateral_speed,
            "slip_angle": state.slip_angle,
            "is_drifting": state.is_drifting,
            "drift_intensity": state.drift_intensity,
            "on_road": state.on_road,
            "surface_type": state.surface_type,
            "surface_grip": state.surface_grip,
            "throttle": state.throttle,
            "brake": state.brake,
            "steering": state.steering,
            "boost_active": state.boost_active,
            "boost_available": state.boost_cooldown_timer <= 0,
            "forward_vector": forward.copy(),
            "right_vector": right.copy(),
        }

    def apply_collision_impulse(self, impulse: Vec2, point: Vec2) -> None:
        """
        Apply a collision impulse (N·s) to the body and count the collision.

        The physics engine resolves most contacts internally; this method is
        for external systems (e.g. custom game logic) that inject impulses
        directly.
        """
        self.body.apply_impulse(impulse, point)
        self.state.collision_count += 1


def create_vehicle_body(config: VehicleConfig, dynamics: str = "v2") -> RigidBody:
    """
    Rigid body matching ``config``.

    The body's local x axis is the heading.  ``"legacy"`` reproduces 0.1.0,
    which put the car's *width* along the heading (a 2 m long, 4.5 m wide
    collision box).
    """
    if dynamics == "legacy":
        width, height = config.width, config.length
    else:
        width, height = config.length, config.width
    return RigidBody(
        mass=config.mass,
        width=width,
        height=height,
        material=PhysicsMaterial(friction=1.0, restitution=0.1),
    )
