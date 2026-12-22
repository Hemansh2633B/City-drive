"""
Two-axle ("bicycle") tyre model used by :class:`~city_drive_rl.vehicles.vehicle.Vehicle`
when ``dynamics="v2"`` (the default).

The model is deliberately small but physical:

* **Tyres** — lateral force follows a smooth curve that peaks at
  ``optimal_slip_angle`` and falls off past it (faster for high
  ``drift_factor``).
* **Load** — static weight plus downforce, shifted between the axles by the
  longitudinal acceleration; grip per newton drops slightly as load rises
  (``load_sensitivity``).
* **Friction ellipse** — longitudinal force (drive or brake) reduces the
  lateral grip still available on that axle.
* **Balance** — the rear axle has slightly more grip (``rear_grip_bias``), so
  a sliding car realigns with its velocity instead of skidding sideways.
* **Braking** — the front brakes act against the front axle's motion, and the
  front's cornering grip is held to the car's static balance (a little under
  it when braking hard), so load transfer under braking cannot spin it.
* **Traction control** — engine force is cut while the rear tyres slide.
* **Stability assist** — when the car slides or rotates faster than the tyres
  can support, a yaw moment proportional to ``stability_assist`` (by default
  ``drift_recovery``) steers it back
  towards its velocity and the steering command.
* **Steering** — the wheel angle follows the input with a first-order lag and
  is limited to roughly what the tyres can use at the current speed; steering
  into a slide unlocks more angle so it can be caught.
* **Stability** — tyre forces are capped at the value that would stop an
  axle's sideways motion within one step, which keeps the explicit
  integrator stable at any speed, including standstill.

Sign convention: ``right`` is the heading rotated by +90 degrees
(``(-sin a, cos a)``).  Positive steering input turns towards ``right``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from city_drive_rl.vehicles.vehicle import VehicleConfig

__all__ = [
    "GRAVITY",
    "LONGITUDINAL_MU",
    "tire_curve",
    "load_factor",
    "axle_loads",
    "max_steer_angle",
    "countersteer_allowance",
    "DynamicsResult",
    "compute_forces",
]

GRAVITY = 9.81
#: Longitudinal friction coefficient per unit of ``grip`` on a dry surface.
LONGITUDINAL_MU = 2.0
#: How strongly longitudinal force consumes lateral grip (friction ellipse).
COMBINED_SLIP = 0.7
#: How far below the car's static balance the front's cornering grip is held at
#: full brake.
BRAKE_UNDERSTEER = 0.1
#: Yaw rate (rad/s) requested per radian of body slip by the stability assist.
ALIGN_GAIN = 1.5
#: Largest share of the total load that longitudinal transfer moves between axles.
MAX_LOAD_TRANSFER = 0.12
AIR_DENSITY = 1.225
ROLLING_ROAD = 0.015
ROLLING_OFFROAD = 0.12


def tire_curve(slip_ratio: float, drift_factor: float) -> float:
    """
    Normalised lateral force for ``slip_ratio = |slip| / optimal_slip``.

    Rises smoothly to ``1`` at ``slip_ratio == 1`` and then drops to
    ``1 - (0.25 + 0.5 * drift_factor)`` once the tyre is fully sliding
    (``slip_ratio >= 3``).
    """
    s = abs(slip_ratio)
    if s < 1.0:
        return s * (2.0 - s)
    drop = 0.25 + 0.5 * drift_factor
    return 1.0 - drop * min(1.0, (s - 1.0) / 2.0)


def load_factor(load: float, static_load: float, sensitivity: float) -> float:
    """Grip-per-newton multiplier: decreases when ``load`` exceeds ``static_load``."""
    if static_load <= 0:
        return 1.0
    return max(0.5, 1.0 - sensitivity * max(0.0, load / static_load - 1.0))


def axle_loads(
    mass: float, downforce_n: float, accel_long: float, cg_height: float, wheelbase: float
) -> tuple[float, float]:
    """Front and rear normal loads (N) including longitudinal load transfer."""
    total = mass * GRAVITY + downforce_n
    limit = MAX_LOAD_TRANSFER * total
    transfer = min(max(mass * accel_long * cg_height / wheelbase, -limit), limit)
    front = total * 0.5 - transfer
    return front, total - front


def countersteer_allowance(steering: float, rear_slip: float, optimal_slip: float) -> float:
    """
    Extra wheel angle available when steering into a slide.

    ``rear_slip`` is the direction the rear axle travels relative to the
    heading (positive towards ``right``).  Zero unless the rear is sliding by
    more than ``optimal_slip`` and the steering points where it is going, so
    ordinary cornering (where they point opposite ways) is unaffected.
    """
    if steering == 0.0:
        return 0.0
    return max(0.0, math.copysign(1.0, steering) * rear_slip - optimal_slip)


def max_steer_angle(
    config: VehicleConfig,
    speed: float,
    lateral_mu: float,
    optimal_slip: float,
    countersteer: float = 0.0,
) -> float:
    """
    Largest wheel angle commanded by full steering input at ``speed``.

    Equals the mechanical ``steering_lock`` at low speed and shrinks towards
    the angle needed to reach the grip limit as speed rises, so the whole
    input range stays useful.  ``countersteer`` (see
    :func:`countersteer_allowance`) widens it again to catch a slide.
    """
    v = max(speed, 1.0)
    grip_limited = math.atan(config.effective_wheelbase * lateral_mu * GRAVITY / (v * v))
    return min(config.steering_lock, grip_limited + 0.5 * optimal_slip + countersteer)


@dataclass
class DynamicsResult:
    """Forces in the body frame plus diagnostics for one step."""

    force_forward: float
    force_right: float
    yaw_torque: float
    steer_angle: float
    front_slip: float
    rear_slip: float


def _lateral_force(
    lat_velocity: float,
    long_velocity: float,
    capacity: float,
    optimal_slip: float,
    drift_factor: float,
    stop_force: float,
) -> tuple[float, float]:
    """Lateral axle force opposing ``lat_velocity``; returns ``(force, slip)``."""
    slip = math.atan2(lat_velocity, abs(long_velocity) + 1e-9)
    magnitude = capacity * tire_curve(abs(slip) / optimal_slip, drift_factor)
    magnitude = min(magnitude, stop_force)
    return (-magnitude if lat_velocity > 0 else magnitude), slip


def compute_forces(
    config: VehicleConfig,
    *,
    vx: float,
    vy: float,
    yaw_rate: float,
    steer_angle: float,
    accel_long: float,
    throttle: float,
    brake: float,
    steering: float,
    boost_active: bool,
    surface_grip: float,
    on_road: bool,
    inertia: float,
    dt: float,
    previous_rear_slip: float = 0.0,
) -> DynamicsResult:
    """
    Compute tyre, engine, brake and resistance forces for one step.

    Parameters are body-frame velocities (``vx`` forward, ``vy`` towards
    ``right``), the yaw rate, the current wheel angle and the longitudinal
    acceleration measured over the previous step (for load transfer).
    """
    m = config.mass
    wheelbase = config.effective_wheelbase
    a = b = wheelbase * 0.5
    speed = math.hypot(vx, vy)

    grip = config.grip * surface_grip
    lateral_mu = config.tire_mu * config.peak_lateral_force * grip
    long_mu = LONGITUDINAL_MU * grip
    optimal_slip = config.optimal_slip_angle * min(max(grip, 0.3), 1.5)

    downforce = 0.0
    if config.downforce > 0:
        downforce = config.downforce * min(1.0, speed / config.top_speed) ** 2
    front_load, rear_load = axle_loads(m, downforce, accel_long, config.cg_height, wheelbase)
    static_load = m * GRAVITY * 0.5

    # Steering actuator: first-order lag towards the speed-limited target.
    slide = math.atan2(vy - b * yaw_rate, abs(vx)) if speed > 3.0 else 0.0
    allowance = countersteer_allowance(steering, slide, optimal_slip)
    target = steering * max_steer_angle(config, speed, lateral_mu, optimal_slip, allowance)
    blend = 1.0 - math.exp(-dt / config.effective_steering_time)
    steer_angle += (target - steer_angle) * blend

    # Longitudinal forces -------------------------------------------------
    engine = 0.0
    if throttle > 0.01:
        ratio = speed / config.top_speed
        torque = max(0.3, 1.0 - 0.5 * ratio)
        limiter = min(1.0, max(0.0, (config.top_speed * 1.02 - speed) / (0.1 * config.top_speed)))
        boost = config.boost_power if boost_active else 1.0
        engine = config.acceleration * m * throttle * torque * limiter * boost

    braking = 0.0
    if brake > 0.01 and vx != 0.0:
        # Never push the car past zero speed (no reversing under braking).
        braking = min(config.brake_force * m * brake, m * abs(vx) / dt)
        braking = -braking if vx > 0 else braking

    # Traction control: cut rear drive while the rear tyres slide.
    slide = min(0.9, max(0.0, abs(previous_rear_slip) / optimal_slip - 1.0))
    rear_engine_scale = 1.0 - config.traction_control * slide

    total_load = front_load + rear_load
    front_brake_share = min(1.0, front_load / total_load + config.brake_bias_offset)
    front_drive = engine * config.drive_bias
    front_long = front_drive + braking * front_brake_share
    rear_long = (
        engine * (1.0 - config.drive_bias) * rear_engine_scale
        + braking * (1.0 - front_brake_share)
    )

    lat_capacity = []
    longs = []
    for load, long_force, bias in (
        (front_load, front_long, 1.0),
        (rear_load, rear_long, config.rear_grip_bias),
    ):
        factor = load_factor(load, static_load, config.load_sensitivity)
        long_limit = long_mu * factor * load
        long_force = min(max(long_force, -long_limit), long_limit)
        usage = COMBINED_SLIP * long_force / long_limit if long_limit > 0 else 0.0
        ellipse = math.sqrt(max(0.0, 1.0 - usage * usage))
        lat_capacity.append(lateral_mu * bias * factor * load * ellipse)
        longs.append(long_force)
    front_long, rear_long = longs
    if braking:
        # Load transfer would give the front far more grip than the rear and
        # spin the car, so the front is held near the static balance.
        balance = (1.0 - BRAKE_UNDERSTEER * brake) / config.rear_grip_bias
        lat_capacity[0] = min(lat_capacity[0], balance * lat_capacity[1])

    # Lateral tyre forces -------------------------------------------------
    cos_d, sin_d = math.cos(steer_angle), math.sin(steer_angle)
    front_vy = vy + a * yaw_rate
    front_long_v = vx * cos_d + front_vy * sin_d
    front_lat_v = -vx * sin_d + front_vy * cos_d
    rear_lat_v = vy - b * yaw_rate
    # Impulse needed to cancel 1 m/s of sideways axle motion.
    stop = 1.0 / (1.0 / m + a * a / inertia) / dt

    front_lat, front_slip = _lateral_force(
        front_lat_v, front_long_v, lat_capacity[0], optimal_slip,
        config.drift_factor, stop * abs(front_lat_v),
    )
    rear_lat, rear_slip = _lateral_force(
        rear_lat_v, vx, lat_capacity[1], optimal_slip,
        config.drift_factor, stop * abs(rear_lat_v),
    )

    # Drive pulls along the steered wheel.  Braking opposes the front axle's
    # motion instead: applied along the wheel, a braked front tyre at large
    # steering angles would push the car against the steering.  With both
    # pedals down only the net of the two counts.
    drive = max(0.0, min(front_drive, front_long))
    brake_force = abs(front_long - drive)
    axle_speed = math.hypot(vx, front_vy)
    brake_x, brake_y = (
        (-brake_force * vx / axle_speed, -brake_force * front_vy / axle_speed)
        if axle_speed > 1e-9 else (0.0, 0.0)
    )
    fx = drive * cos_d + brake_x - front_lat * sin_d + rear_long
    fy_front = drive * sin_d + brake_y + front_lat * cos_d
    fy = fy_front + rear_lat
    torque = a * fy_front - b * rear_lat

    # Stability assist: when sliding or over-rotating, pull the yaw rate
    # towards what the steering and the tyres support and turn the nose back
    # towards the velocity vector.
    if speed > 3.0:
        limit = lateral_mu * GRAVITY / speed
        command = min(max(vx * math.tan(steer_angle) / wheelbase, -limit), limit)
        over_rotating = abs(yaw_rate) > abs(command) * 1.2 + 0.15
        if over_rotating or abs(rear_slip) > 1.5 * optimal_slip:
            desired = command + ALIGN_GAIN * math.atan2(vy, abs(vx))
            gain = config.effective_stability_assist * (2.0 if over_rotating else 1.0)
            torque -= inertia * gain * (yaw_rate - desired)

    # Aerodynamic drag and rolling resistance oppose the velocity vector.
    if speed > 1e-9:
        drag = 0.5 * AIR_DENSITY * config.drag_coefficient * config.width * config.length * 0.8
        rolling = (ROLLING_ROAD if on_road else ROLLING_OFFROAD) * m * GRAVITY
        resist = min(drag * speed * speed + rolling, m * speed / dt)
        fx -= resist * vx / speed
        fy -= resist * vy / speed

    return DynamicsResult(
        force_forward=fx,
        force_right=fy,
        yaw_torque=torque,
        steer_angle=steer_angle,
        front_slip=front_slip,
        rear_slip=rear_slip,
    )
