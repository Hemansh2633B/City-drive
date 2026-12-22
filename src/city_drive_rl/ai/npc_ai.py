"""
Scripted NPC Opponent AI

Baseline AI for racing opponents with multiple difficulty profiles.
Deterministic, no machine learning required.

Each driver follows the racing line with pure-pursuit steering, plans its
speed from the curvature ahead (and its car's grip), moves aside to pass
slower cars and reverses out when stuck.
"""

import math
from dataclasses import dataclass, replace
from enum import Enum

from city_drive_rl.core.math import (
    Vec2,
    clamp,
    vec2,
    vec2_dot,
    vec2_length,
    vec2_sub,
)
from city_drive_rl.core.physics import PhysicsWorld
from city_drive_rl.core.random import DeterministicRNG
from city_drive_rl.track.geometry import TrackGeometry
from city_drive_rl.track.track import Track
from city_drive_rl.vehicles.dynamics import (
    GRAVITY,
    LONGITUDINAL_MU,
    countersteer_allowance,
    max_steer_angle,
)
from city_drive_rl.vehicles.vehicle import Vehicle

__all__ = [
    "AIProfile",
    "AIProfileConfig",
    "AIDecision",
    "AI_PROFILES",
    "NPCAI",
    "create_npc_ai",
    "get_ai_profile",
    "list_ai_profiles",
]

#: Fastest a driver moves its aim sideways (m/s); quicker changes overshoot.
LANE_CHANGE_RATE = 5.0
#: Extra wheel angle (rad) per rad/s of missing yaw rate, against understeer.
YAW_RATE_FEEDBACK = 0.15


class AIProfile(Enum):
    BEGINNER = "beginner"
    NORMAL = "normal"
    EXPERT = "expert"
    AGGRESSIVE = "aggressive"
    DEFENSIVE = "defensive"
    RANDOMIZED = "randomized"


@dataclass
class AIProfileConfig:
    """Configuration for an AI driving profile."""
    target_speed_factor: float = 0.75      # Fraction of max speed to target
    braking_distance_factor: float = 1.3   # How early to brake (multiplier)
    reaction_time: float = 0.15            # Seconds of input delay
    overtake_threshold: float = 0.7        # Required advantage to attempt overtake
    aggression: float = 0.4                # General aggression level
    error_rate: float = 0.05               # Random mistake probability
    corner_speed_factor: float = 0.9       # Speed in corners relative to optimal
    follow_distance: float = 15.0          # Preferred distance to car ahead
    defense_tendency: float = 0.5          # How much to defend position
    recovery_speed: float = 1.0            # How fast to recover from mistakes


# Default profiles
AI_PROFILES = {
    AIProfile.BEGINNER: AIProfileConfig(
        target_speed_factor=0.5,
        braking_distance_factor=1.8,
        reaction_time=0.3,
        overtake_threshold=0.9,
        aggression=0.1,
        error_rate=0.15,
        corner_speed_factor=0.7,
        follow_distance=25.0,
        defense_tendency=0.2,
        recovery_speed=0.7
    ),
    AIProfile.NORMAL: AIProfileConfig(
        target_speed_factor=0.75,
        braking_distance_factor=1.3,
        reaction_time=0.15,
        overtake_threshold=0.7,
        aggression=0.4,
        error_rate=0.05,
        corner_speed_factor=0.85,
        follow_distance=15.0,
        defense_tendency=0.5,
        recovery_speed=1.0
    ),
    AIProfile.EXPERT: AIProfileConfig(
        target_speed_factor=0.95,
        braking_distance_factor=1.0,
        reaction_time=0.05,
        overtake_threshold=0.5,
        aggression=0.7,
        error_rate=0.01,
        corner_speed_factor=1.0,
        follow_distance=10.0,
        defense_tendency=0.6,
        recovery_speed=1.3
    ),
    AIProfile.AGGRESSIVE: AIProfileConfig(
        target_speed_factor=1.0,
        braking_distance_factor=0.8,
        reaction_time=0.02,
        overtake_threshold=0.3,
        aggression=0.9,
        error_rate=0.02,
        corner_speed_factor=0.95,
        follow_distance=8.0,
        defense_tendency=0.8,
        recovery_speed=1.2
    ),
    AIProfile.DEFENSIVE: AIProfileConfig(
        target_speed_factor=0.8,
        braking_distance_factor=1.5,
        reaction_time=0.1,
        overtake_threshold=0.8,
        aggression=0.2,
        error_rate=0.03,
        corner_speed_factor=0.85,
        follow_distance=20.0,
        defense_tendency=0.9,
        recovery_speed=1.1
    )
}


@dataclass
class AIDecision:
    """AI driving decision for one frame."""
    steering: float = 0.0      # -1 to 1
    throttle: float = 0.0      # 0 to 1
    brake: float = 0.0         # 0 to 1
    boost: bool = False
    reverse: bool = False  # drive backwards (stuck recovery)
    target_waypoint: Vec2 | None = None
    target_speed: float = 0.0


class NPCAI:
    """
    Scripted NPC AI controller.

    Uses racing line following with:
    - Lookahead steering (pure pursuit)
    - Speed planning based on curvature
    - Obstacle/car avoidance
    - Overtaking logic
    - Defensive driving
    - Mistake simulation
    - Deterministic behavior from seed
    """

    def __init__(self, vehicle: Vehicle, track: Track, profile: AIProfile,
                 rng: DeterministicRNG, physics_world: PhysicsWorld):
        if profile not in AIProfile:
            raise ValueError(
                f"Unknown AI profile {profile!r}. "
                f"Available: {[p.value for p in AIProfile]}"
            )
        if not isinstance(track.racing_line, list) or not track.racing_line:
            raise ValueError("NPCAI requires a track with a non-empty racing line.")
        self.vehicle = vehicle
        self.track = track
        self.rng = rng
        self.physics_world = physics_world
        self.profile = profile

        # The randomized profile starts from the normal personality and
        # perturbs it deterministically from the provided RNG.
        if profile is AIProfile.RANDOMIZED:
            self.profile_config = AIProfileConfig(**AI_PROFILES[AIProfile.NORMAL].__dict__)
            self._randomize_personality()
        else:
            self.profile_config = AI_PROFILES[profile]

        # State
        self.geometry = TrackGeometry(track)
        self._s: float | None = None  # arc length along the track
        self._lateral = 0.0  # offset from the centerline, positive right
        self._lane: float | None = None  # lateral offset currently aimed at
        self.reaction_timer = 0.0
        self.last_decision = AIDecision()
        self.stuck_timer = 0.0
        self.recovery_mode = False
        self.recovery_timer = 0.0
        self.overtake_target: Vehicle | None = None
        self.overtake_side: int = 0  # -1 left, 1 right
        self.overtake_timer = 0.0
        self.closest_ahead: Vehicle | None = None
        self.closest_ahead_dist = float("inf")
        self.closest_behind: Vehicle | None = None
        self.closest_behind_dist = float("inf")
        self.alongside: list[Vehicle] = []  # cars overlapping lengthwise
        self._nearby: list[tuple[Vehicle, float, float]] = []  # car, gap, lateral

    def _randomize_personality(self) -> None:
        """Generate random personality for randomized profile."""
        # Base on normal, then vary
        base = AI_PROFILES[AIProfile.NORMAL]
        self.profile_config = AIProfileConfig(
            target_speed_factor=clamp(base.target_speed_factor + self.rng.normal(0, 0.15), 0.3, 1.0),
            braking_distance_factor=clamp(
                base.braking_distance_factor + self.rng.normal(0, 0.2), 0.5, 2.5
            ),
            reaction_time=clamp(base.reaction_time + abs(self.rng.normal(0, 0.05)), 0.0, 0.5),
            overtake_threshold=clamp(
                base.overtake_threshold + self.rng.normal(0, 0.15), 0.2, 1.0
            ),
            aggression=clamp(base.aggression + self.rng.normal(0, 0.2), 0.0, 1.0),
            error_rate=clamp(base.error_rate + abs(self.rng.normal(0, 0.03)), 0.0, 0.3),
            corner_speed_factor=clamp(
                base.corner_speed_factor + self.rng.normal(0, 0.1), 0.5, 1.1
            ),
            follow_distance=clamp(base.follow_distance + self.rng.normal(0, 5.0), 5.0, 40.0),
            defense_tendency=clamp(base.defense_tendency + self.rng.normal(0, 0.15), 0.0, 1.0),
            recovery_speed=clamp(base.recovery_speed + self.rng.normal(0, 0.15), 0.5, 1.5)
        )

    def update(self, dt: float, opponents: list[Vehicle]) -> AIDecision:
        """Update AI and return driving decision."""
        state = self.vehicle.state
        self.reaction_timer += dt
        self.overtake_timer = max(0.0, self.overtake_timer - dt)
        self._locate()

        # Check if stuck
        if state.speed < 2.0:
            self.stuck_timer += dt
        else:
            self.stuck_timer = 0.0

        # Recovery mode
        if self.stuck_timer > 3.0 or self.recovery_mode:
            return self._recovery_behavior(dt)

        # Make decision (with reaction delay)
        if self.reaction_timer >= self.profile_config.reaction_time:
            elapsed = self.reaction_timer
            self.reaction_timer = 0.0
            self._scan_environment(opponents)
            self.last_decision = self._make_decision(elapsed)

        # Mistakes affect this frame only, not the stored decision.
        return self._apply_errors(replace(self.last_decision))

    def _locate(self) -> None:
        """Track the car's arc length (searching globally after a teleport)."""
        position = self.vehicle.state.position
        if self._s is not None:
            s, lateral = self.geometry.project(position, near=self._s, window=30.0)
            if abs(lateral) < 30.0:
                self._s, self._lateral = s, lateral
                return
        self._s, self._lateral = self.geometry.project(position)

    def _scan_environment(self, opponents: list[Vehicle]) -> None:
        """
        Find the nearest car blocking the way ahead (or being passed), the
        nearest car behind and the cars running alongside.
        """
        self.closest_ahead = None
        self.closest_ahead_dist = float("inf")
        self.closest_behind = None
        self.closest_behind_dist = float("inf")
        self.alongside = []
        self._nearby = []

        position = self.vehicle.state.position
        config = self.vehicle.config
        for opp in opponents:
            if opp is self.vehicle:
                continue
            if vec2_length(vec2_sub(opp.state.position, position)) > 60.0:
                continue
            s, lateral = self.geometry.project(opp.state.position)
            gap = float(self.geometry.difference(s, self._s))
            self._nearby.append((opp, gap, lateral))
            if abs(gap) < config.length + 0.5:
                self.alongside.append(opp)
            if gap >= 0.0:
                passing = opp is self.overtake_target and self.overtake_timer > 0.0
                in_the_way = abs(lateral - self._lateral) < config.width + 1.0
                if (passing or in_the_way) and gap < self.closest_ahead_dist:
                    self.closest_ahead, self.closest_ahead_dist = opp, gap
            elif -gap < self.closest_behind_dist:
                self.closest_behind, self.closest_behind_dist = opp, -gap

    def _make_decision(self, elapsed: float) -> AIDecision:
        """Aim at a point ahead and drive at the planned speed."""
        state = self.vehicle.state
        config = self.vehicle.config
        geometry = self.geometry

        # Less grip (snow, slippery cars) means gentler, longer-range driving.
        ease = math.sqrt(clamp(config.grip * state.surface_grip, 0.25, 1.0))
        # Off the road, head back to the middle of it.
        lookahead = clamp(
            (5.0 + 0.45 * state.speed) / ease, 6.0 if state.on_road else 8.0, 35.0
        )
        s_target = self._s + lookahead
        target = geometry.racing_point_at(s_target)
        target_speed = self._planned_speed()

        # Leave the racing line to make room, to pass, or to defend.
        half_room = max(0.0, self.track.road_width * 0.5 - config.width * 0.5 - 0.5)
        tangent = geometry.tangent_at(s_target)
        right = vec2(-tangent[1], tangent[0])
        racing_lane = float(vec2_dot(vec2_sub(target, geometry.point_at(s_target)), right))
        lane = None
        if not state.on_road:
            lane = 0.0
            self._lane = None
        else:
            lane = self._passing_lane(half_room, target_speed)
            if lane is None:
                lane = self._defending_lane(half_room)
            target_speed = min(target_speed, self._following_speed())
            lane = self._side_by_side_lane(lane, racing_lane, half_room)
            # Change lanes gradually, starting from where the car is.
            wanted = racing_lane if lane is None else lane
            current = self._lateral if self._lane is None else self._lane
            step = LANE_CHANGE_RATE * ease * ease * elapsed
            self._lane = current + clamp(wanted - current, -step, step)
        aim = lane if self._lane is None else self._lane
        target = geometry.point_at(s_target) + right * aim

        grip = config.grip * state.surface_grip
        optimal_slip = config.optimal_slip_angle * min(max(grip, 0.3), 1.5)
        # While sliding, aim from the direction of travel: that counter-steers.
        body_slip = 0.0
        sliding = abs(state.rear_slip) > 2.0 * optimal_slip
        if sliding and state.speed > 5.0 and state.forward_speed > 0.0:
            body_slip = math.atan2(state.lateral_speed, state.forward_speed)
        heading = state.angle + body_slip
        forward = vec2(math.cos(heading), math.sin(heading))
        to_target = vec2_sub(target, state.position)
        distance = max(vec2_length(to_target), 1e-6)
        ahead = vec2_dot(to_target, forward) / distance
        side = vec2_dot(to_target, vec2(-forward[1], forward[0])) / distance

        if ahead < 0.0:  # facing the wrong way: turn around
            steering = 1.0 if side >= 0.0 else -1.0
            target_speed = min(target_speed, 8.0)
        else:
            curvature = 2.0 * side / distance  # pure pursuit
            wheel = body_slip + math.atan(config.effective_wheelbase * curvature)
            if state.forward_speed > 5.0:
                wheel += YAW_RATE_FEEDBACK * (state.speed * curvature - state.angular_velocity)
            steering = wheel / max_steer_angle(
                config,
                state.speed,
                config.tire_mu * config.peak_lateral_force * grip,
                optimal_slip,
                countersteer_allowance(wheel, state.rear_slip, optimal_slip),
            )

        error = target_speed - state.forward_speed
        if error > 1.0:
            throttle, brake = 1.0, 0.0
        elif error > -1.0:
            throttle, brake = 0.3, 0.0
        else:
            throttle, brake = 0.0, clamp(-error / 3.0, 0.1, 1.0)
        # Braking takes grip the rear needs to recover from a slide.  Off the
        # road slowing down matters more than holding the line.
        if state.on_road and abs(state.rear_slip) > 1.5 * optimal_slip:
            brake = 0.0
        # Ease off on the loose surface and while the rear is sliding.
        if not state.on_road:
            throttle = min(throttle, 0.4)
        if abs(state.rear_slip) > 2.0 * config.optimal_slip_angle:
            throttle = min(throttle, 0.2)

        boost = (
            state.on_road
            and lane is not None
            and config.has_boost
            and state.boost_cooldown_timer <= 0
            and error > 0.0
        )
        return AIDecision(
            steering=clamp(steering, -1.0, 1.0),
            throttle=throttle,
            brake=brake,
            boost=boost,
            target_waypoint=target,
            target_speed=target_speed,
        )

    def _planned_speed(self) -> float:
        """Speed from the corners ahead, the profile and the road surface."""
        config = self.vehicle.config
        profile = self.profile_config
        grip = config.grip * config.surface_grip_modifiers.get(self.track.theme, 1.0)
        # Look slightly ahead to make up for the steering and reaction lag.
        # Drift-prone cars lose the rear sooner, so they keep more in reserve.
        margin = 0.85 - 0.35 * config.drift_factor
        # They also brake earlier and more gently: hard braking into a bend spins them.
        decel = min(0.5 * config.brake_force, 0.6 * LONGITUDINAL_MU * grip * GRAVITY)
        decel *= 1.0 - 0.4 * config.drift_factor
        limit = self.geometry.speed_limit(
            self._s + 0.25 * self.vehicle.state.speed,
            lateral_accel=margin * config.tire_mu * config.peak_lateral_force * grip * GRAVITY,
            decel=decel / profile.braking_distance_factor,
            top_speed=config.top_speed,
        )
        speed = min(
            config.top_speed * profile.target_speed_factor,
            limit * profile.corner_speed_factor,
        )
        if not self.vehicle.state.on_road:
            speed = min(speed, 7.0)
        return speed

    def _passing_lane(self, half_room: float, planned_speed: float) -> float | None:
        """Lateral offset to get past a slower car ahead, or ``None``."""
        other = self.closest_ahead
        reach = self.profile_config.follow_distance + 0.5 * self.vehicle.state.speed
        if other is None or self.closest_ahead_dist > reach:
            return None
        _, other_lateral = self.geometry.project(other.state.position)
        faster = planned_speed > other.state.speed * (
            1.0 + 0.1 * self.profile_config.overtake_threshold
        )
        offset = self.vehicle.config.width + 1.0
        # The lane already aimed for, not wherever the car has drifted to.
        held = self._lateral if self._lane is None else self._lane
        held = clamp(held, -half_room, half_room)
        if self.overtake_timer <= 0.0 or other is not self.overtake_target:
            if not faster:
                return held  # stay put and follow
            # Try the roomier side first; never squeeze into an occupied lane.
            first = 1 if other_lateral <= 0.0 else -1
            for side in (first, -first):
                lane = clamp(other_lateral + side * offset, -half_room, half_room)
                if abs(lane - other_lateral) > self.vehicle.config.width and self._lane_free(
                    lane, other
                ):
                    break
            else:
                return held
            self.overtake_side = side
            self.overtake_target = other
            self.overtake_timer = 2.0 + 2.0 * self.profile_config.aggression
        lane = other_lateral + self.overtake_side * offset
        return clamp(lane, -half_room, half_room)

    def _lane_free(self, lane: float, passing: Vehicle) -> bool:
        """No other car in ``lane`` alongside or just ahead."""
        reach = self.vehicle.config.length + 0.6 * self.vehicle.state.speed
        width = self.vehicle.config.width + 0.5
        return not any(
            other is not passing
            and -self.vehicle.config.length - 1.0 < gap < reach
            and abs(lateral - lane) < width
            for other, gap, lateral in self._nearby
        )

    def _following_speed(self) -> float:
        """Speed cap that eases up to a comfortable gap behind any car in the way."""
        width = self.vehicle.config.width + 0.3  # more than this apart: room to go by
        gap = self.vehicle.config.length + 0.2 * self.profile_config.follow_distance
        # Not just ``closest_ahead``: while passing one car, another may be in the way.
        return min(
            (
                max(other.state.speed + 0.8 * (distance - gap), 3.0)
                for other, distance, lateral in self._nearby
                if distance >= 0.0 and abs(lateral - self._lateral) < width
            ),
            default=float("inf"),
        )

    def _defending_lane(self, half_room: float) -> float | None:
        """Move towards the side of a car close behind (but not alongside)."""
        other = self.closest_behind
        if (
            other is None
            or other in self.alongside
            or self.closest_behind_dist > 15.0
            or self.profile_config.defense_tendency <= 0.5
        ):
            return None
        _, other_lateral = self.geometry.project(other.state.position)
        return clamp(other_lateral * self.profile_config.defense_tendency, -half_room, half_room)

    def _side_by_side_lane(
        self, lane: float | None, racing_lane: float, half_room: float
    ) -> float | None:
        """Never steer into a car running alongside."""
        if not self.alongside:
            return lane
        if lane is None:  # current aim: the racing line
            lane = racing_lane
        gap = self.vehicle.config.width + 1.0
        for other in self.alongside:
            _, other_lateral = self.geometry.project(other.state.position)
            if self._lateral >= other_lateral:
                lane = max(lane, other_lateral + gap)
            else:
                lane = min(lane, other_lateral - gap)
        return clamp(lane, -half_room, half_room)

    def _recovery_behavior(self, dt: float) -> AIDecision:
        """Back out when stuck, turning the nose towards the track direction."""
        if not self.recovery_mode:
            self.recovery_mode = True
            self.recovery_timer = 0.0

        self.recovery_timer += dt

        if self.recovery_timer < 1.5:
            state = self.vehicle.state
            tangent = self.geometry.tangent_at(self._s)
            right = vec2(-math.sin(state.angle), math.cos(state.angle))
            # Steering acts the other way round in reverse.
            steering = -1.0 if vec2_dot(tangent, right) >= 0.0 else 1.0
            return AIDecision(steering=steering, throttle=0.6, reverse=True)

        self.recovery_mode = False
        self.stuck_timer = 0.0
        self._lane = None
        self.last_decision = self._make_decision(dt)
        return self.last_decision

    def _apply_errors(self, decision: AIDecision) -> AIDecision:
        """Apply random errors based on error rate."""
        if self.rng.random() < self.profile_config.error_rate:
            # Random mistake
            error_type = self.rng.integers(0, 4)
            if error_type == 0:
                decision.steering += self.rng.normal(0, 0.3)
            elif error_type == 1:
                decision.throttle *= 0.5
            elif error_type == 2:
                decision.brake = max(decision.brake, 0.3)
            elif error_type == 3:
                decision.steering *= -1  # Wrong way momentarily

        decision.steering = clamp(decision.steering, -1.0, 1.0)
        decision.throttle = clamp(decision.throttle, 0.0, 1.0)
        decision.brake = clamp(decision.brake, 0.0, 1.0)

        return decision


def create_npc_ai(vehicle: Vehicle, track: Track, profile: AIProfile,
                  rng: DeterministicRNG, physics_world: PhysicsWorld) -> NPCAI:
    """Factory function to create NPC AI."""
    return NPCAI(vehicle, track, profile, rng, physics_world)


def get_ai_profile(profile: AIProfile) -> AIProfileConfig:
    """
    Return the fixed configuration for a profile.

    Raises
    ------
    ValueError
        For ``AIProfile.RANDOMIZED`` (its personality is sampled per NPC
        from the stream RNG) or unknown profiles.
    """
    if isinstance(profile, str):
        profile = AIProfile(profile)
    if profile is AIProfile.RANDOMIZED:
        raise ValueError(
            "AIProfile.RANDOMIZED has no fixed configuration; it is sampled "
            "per NPC when the controller is constructed."
        )
    if profile not in AI_PROFILES:
        raise ValueError(
            f"Unknown AI profile {profile!r}. Available: {[p.value for p in AIProfile]}"
        )
    return AI_PROFILES[profile]


def list_ai_profiles() -> list[AIProfile]:
    """List all available AI profiles."""
    return list(AIProfile)

