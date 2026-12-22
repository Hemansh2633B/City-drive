"""
Deterministic 2D rigid-body physics.

Fixed-timestep integration with SAT collision detection and impulse-based
resolution.  The world is stepped with a caller-provided ``dt`` which is
split into ``config.game.physics_substeps`` substeps for stability.

Force lifecycle
---------------
Bodies accumulate forces (e.g. from :class:`~city_drive_rl.vehicles.vehicle.Vehicle`)
via :meth:`RigidBody.apply_force`.  Forces persist across all substeps of a
single :meth:`PhysicsWorld.step` call and are cleared once at the end of the
step, so a force applied before a step acts over the full ``dt``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from city_drive_rl.core.math import (
    Vec2,
    clamp,
    get_rect_corners,
    line_intersection,
    sat_collision,
    vec2,
    vec2_add,
    vec2_distance,
    vec2_dot,
    vec2_length,
    vec2_mul,
    vec2_sub,
    vec2_zero,
)
from city_drive_rl.core.random import DeterministicRNG

__all__ = [
    "PhysicsMaterial",
    "CollisionInfo",
    "RigidBody",
    "PhysicsWorld",
]


@dataclass
class PhysicsMaterial:
    """Surface material properties used during collision response.

    Attributes
    ----------
    friction: float
        Coulomb friction coefficient used when clamping tangential impulses.
    restitution: float
        Bounciness in ``[0, 1]``; ``0`` is inelastic.
    density: float
        Reserved for mass/area calculations; not currently consumed by the
        integrator.
    """

    friction: float = 1.0
    restitution: float = 0.1
    density: float = 1.0

    def __post_init__(self) -> None:
        if self.friction < 0:
            raise ValueError(f"friction must be >= 0, got {self.friction}")
        if not 0.0 <= self.restitution <= 1.0:
            raise ValueError(f"restitution must be in [0, 1], got {self.restitution}")
        if self.density <= 0:
            raise ValueError(f"density must be > 0, got {self.density}")


@dataclass
class CollisionInfo:
    """Information about one collision contact.

    ``normal`` points from body A toward body B.  ``relative_velocity`` is
    ``v_b - v_a`` at contact time.
    """

    body_a: int
    body_b: int
    normal: Vec2
    penetration: float
    point: Vec2
    relative_velocity: Vec2


@dataclass
class RigidBody:
    """
    2D rigid body (oriented box) for the physics simulation.

    Parameters
    ----------
    id:
        Body id; normally assigned by :meth:`PhysicsWorld.add_body`.
    position, angle:
        World transform (metres, radians).
    velocity, angular_velocity:
        Linear (m/s) and angular (rad/s) velocity.
    mass:
        Mass in kg.  A value ``<= 0`` makes the body static (infinite mass,
        zero inverse mass/inertia); such bodies never move.
    width, height:
        Box dimensions in metres (width along local x, height along local y).
    material:
        Collision material.
    is_static:
        Forced to ``True`` when mass ``<= 0``.
    is_sensor:
        Sensor bodies are detected but excluded from this engine's
        collision response (contacts are reported, resolution is skipped by
        the world only when either body is a sensor — see
        :meth:`PhysicsWorld._check_collision`).
    enabled:
        Disabled bodies are ignored by broad phase and raycasts.

    Notes
    -----
    Moments of inertia assume a uniform rectangular plate:
    ``I = m * (w^2 + h^2) / 12``.
    """

    id: int = 0
    position: Vec2 = field(default_factory=vec2_zero)
    angle: float = 0.0
    velocity: Vec2 = field(default_factory=vec2_zero)
    angular_velocity: float = 0.0
    force: Vec2 = field(default_factory=vec2_zero)
    torque: float = 0.0
    mass: float = 1.0
    inv_mass: float = 1.0
    inertia: float = 1.0
    inv_inertia: float = 1.0
    width: float = 1.0
    height: float = 1.0
    material: PhysicsMaterial = field(default_factory=PhysicsMaterial)
    is_static: bool = False
    is_sensor: bool = False
    enabled: bool = True
    on_collision: Callable[..., None] | None = None
    _corners: np.ndarray | None = None
    _corners_dirty: bool = True

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                f"Body width/height must be > 0 (got {self.width} x {self.height})."
            )
        if self.mass > 0:
            self.inv_mass = 1.0 / self.mass
            self.inertia = self.mass * (self.width**2 + self.height**2) / 12.0
            self.inv_inertia = 1.0 / self.inertia
        else:
            # Zero or negative mass => static body (deliberate: walls, ground).
            self.inv_mass = 0.0
            self.inertia = 0.0
            self.inv_inertia = 0.0
            self.is_static = True

    def get_corners(self) -> np.ndarray:
        """Return the world-space corners as a ``(4, 2)`` float64 array."""
        if self._corners_dirty or self._corners is None:
            self._corners = get_rect_corners(
                self.position[0], self.position[1],
                self.width, self.height, self.angle,
            )
            self._corners_dirty = False
        return self._corners

    def apply_force(self, force: Vec2, point: Vec2 | None = None) -> None:
        """
        Accumulate a force (N) for the current step.

        If ``point`` is given, the force also contributes torque about the
        centre of mass.
        """
        self.force = vec2_add(self.force, force)
        if point is not None:
            r = vec2_sub(point, self.position)
            self.torque += r[0] * force[1] - r[1] * force[0]

    def apply_impulse(self, impulse: Vec2, point: Vec2 | None = None) -> None:
        """
        Apply an instantaneous impulse (N·s) immediately.

        Static bodies ignore impulses.  If ``point`` is given, angular
        impulse is applied as well.
        """
        if self.is_static:
            return
        self.velocity = vec2_add(self.velocity, vec2_mul(impulse, self.inv_mass))
        if point is not None:
            r = vec2_sub(point, self.position)
            self.angular_velocity += (
                (r[0] * impulse[1] - r[1] * impulse[0]) * self.inv_inertia
            )
        self._corners_dirty = True

    def clear_forces(self) -> None:
        """Clear accumulated force and torque."""
        self.force = vec2_zero()
        self.torque = 0.0

    def integrate(self, dt: float) -> None:
        """
        Integrate motion with semi-implicit Euler over ``dt`` seconds.

        Forces are *not* cleared here; :meth:`PhysicsWorld.step` clears them
        after all substeps so a force acts over the full step duration.
        Static bodies do not move.
        """
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if self.is_static:
            return

        acceleration = vec2_mul(self.force, self.inv_mass)
        self.velocity = vec2_add(self.velocity, vec2_mul(acceleration, dt))
        self.position = vec2_add(self.position, vec2_mul(self.velocity, dt))

        angular_accel = self.torque * self.inv_inertia
        self.angular_velocity += angular_accel * dt
        self.angle += self.angular_velocity * dt

        # Wrap angle to (-pi, pi].
        while self.angle > np.pi:
            self.angle -= 2 * np.pi
        while self.angle <= -np.pi:
            self.angle += 2 * np.pi

        self._corners_dirty = True


class PhysicsWorld:
    """
    Deterministic 2D physics world.

    Features:

    * Fixed-timestep stepping with configurable substeps.
    * SAT-based collision detection for convex boxes.
    * Impulse-based resolution with friction and positional correction.
    * Spatial-hash broad phase with deterministic pair ordering.
    * Segment raycasts for sensors.

    Parameters
    ----------
    config:
        Simulation configuration; must provide ``game.physics_substeps``.
    rng:
        Deterministic RNG reserved for future stochastic physics effects.
        The integrator itself is fully deterministic and does not draw from
        it.
    body_contacts:
        When ``False``, moving bodies pass through each other, so none can
        affect another.  Static bodies still collide with them.
    """

    def __init__(
        self, config, rng: DeterministicRNG, *, body_contacts: bool = True
    ) -> None:
        if not hasattr(config, "game") or not hasattr(config.game, "physics_substeps"):
            raise ValueError("config must provide game.physics_substeps")
        substeps = int(config.game.physics_substeps)
        if substeps < 1:
            raise ValueError(f"physics_substeps must be >= 1, got {substeps}")
        self.config = config
        self.rng = rng
        self.body_contacts = bool(body_contacts)
        self.bodies: list[RigidBody] = []
        self.static_bodies: list[RigidBody] = []
        self._next_body_id = 1
        self._spatial_hash: dict[tuple[int, int], list[int]] = {}
        self._cell_size = 50.0  # metres

    # ------------------------------------------------------------------
    # Body management
    # ------------------------------------------------------------------
    def add_body(self, body: RigidBody) -> int:
        """
        Add a body and assign it a unique id.

        The id is returned.  Re-adding a body raises ``ValueError``.
        """
        if any(b is body for b in self.bodies) or any(b is body for b in self.static_bodies):
            raise ValueError(f"Body id {body.id} is already in this world.")
        body.id = self._next_body_id
        self._next_body_id += 1
        if body.is_static:
            self.static_bodies.append(body)
        else:
            self.bodies.append(body)
        return body.id

    def remove_body(self, body_id: int) -> bool:
        """Remove a body by id.  Returns ``True`` if a body was removed."""
        for i, body in enumerate(self.bodies):
            if body.id == body_id:
                self.bodies.pop(i)
                return True
        for i, body in enumerate(self.static_bodies):
            if body.id == body_id:
                self.static_bodies.pop(i)
                return True
        return False

    def get_body(self, body_id: int) -> RigidBody | None:
        """Return the body with the given id, or ``None``."""
        for body in self.bodies:
            if body.id == body_id:
                return body
        for body in self.static_bodies:
            if body.id == body_id:
                return body
        return None

    def clear(self) -> None:
        """Remove all bodies and reset id allocation and broad-phase state."""
        self.bodies.clear()
        self.static_bodies.clear()
        self._spatial_hash.clear()
        self._next_body_id = 1

    # ------------------------------------------------------------------
    # Broad phase
    # ------------------------------------------------------------------
    def _build_spatial_hash(self) -> None:
        self._spatial_hash.clear()
        for body in self.bodies + self.static_bodies:
            if not body.enabled:
                continue
            corners = body.get_corners()
            min_cell_x = int(np.min(corners[:, 0]) // self._cell_size)
            max_cell_x = int(np.max(corners[:, 0]) // self._cell_size)
            min_cell_y = int(np.min(corners[:, 1]) // self._cell_size)
            max_cell_y = int(np.max(corners[:, 1]) // self._cell_size)
            for cx in range(min_cell_x, max_cell_x + 1):
                for cy in range(min_cell_y, max_cell_y + 1):
                    self._spatial_hash.setdefault((cx, cy), []).append(body.id)

    def _get_potential_pairs(self) -> list[tuple[int, int]]:
        pairs = set()
        for cell_bodies in self._spatial_hash.values():
            for i in range(len(cell_bodies)):
                for j in range(i + 1, len(cell_bodies)):
                    a_id, b_id = cell_bodies[i], cell_bodies[j]
                    if a_id > b_id:
                        a_id, b_id = b_id, a_id
                    pairs.add((a_id, b_id))
        return sorted(pairs)

    # ------------------------------------------------------------------
    # Narrow phase / resolution
    # ------------------------------------------------------------------
    def _check_collision(
        self, body_a: RigidBody, body_b: RigidBody
    ) -> CollisionInfo | None:
        if not body_a.enabled or not body_b.enabled:
            return None
        if body_a.is_static and body_b.is_static:
            return None

        poly_a = body_a.get_corners()
        poly_b = body_b.get_corners()
        # Boxes whose circumscribed circles are apart cannot overlap.
        offset = (poly_a[0] + poly_a[2] - poly_b[0] - poly_b[2]) * 0.5
        reach = 0.5 * (
            math.hypot(*(poly_a[2] - poly_a[0])) + math.hypot(*(poly_b[2] - poly_b[0]))
        )
        if math.hypot(*offset) > reach + 1e-6:
            return None
        colliding, normal, penetration = sat_collision(poly_a, poly_b)
        if not colliding:
            return None

        center_a = np.mean(poly_a, axis=0)
        center_b = np.mean(poly_b, axis=0)
        point = (center_a + center_b) * 0.5
        rel_vel = vec2_sub(body_b.velocity, body_a.velocity)
        return CollisionInfo(
            body_a=body_a.id,
            body_b=body_b.id,
            normal=normal,
            penetration=penetration,
            point=vec2(float(point[0]), float(point[1])),
            relative_velocity=rel_vel,
        )

    def _resolve_collision(self, info: CollisionInfo) -> None:
        body_a = self.get_body(info.body_a)
        body_b = self.get_body(info.body_b)
        if body_a is None or body_b is None:
            return
        if body_a.is_sensor or body_b.is_sensor:
            # Sensors detect but never respond.
            return

        friction = min(body_a.material.friction, body_b.material.friction)
        restitution = max(body_a.material.restitution, body_b.material.restitution)

        inv_mass_sum = body_a.inv_mass + body_b.inv_mass
        if inv_mass_sum == 0:
            return  # both static

        ra = vec2_sub(info.point, body_a.position)
        rb = vec2_sub(info.point, body_b.position)

        def contact_velocity() -> Vec2:
            """Velocity of B relative to A at the contact point, spin included."""
            wa, wb = body_a.angular_velocity, body_b.angular_velocity
            return vec2(
                body_b.velocity[0] - wb * rb[1] - body_a.velocity[0] + wa * ra[1],
                body_b.velocity[1] + wb * rb[0] - body_a.velocity[1] - wa * ra[0],
            )

        def apply(direction: Vec2, magnitude: float) -> None:
            """Push B (and pull A) along ``direction`` at the contact point."""
            impulse = vec2_mul(direction, magnitude)
            body_a.apply_impulse(vec2_mul(impulse, -1.0), info.point)
            body_b.apply_impulse(impulse, info.point)

        def effective_mass(direction: Vec2) -> float:
            """Impulse needed per unit change of contact velocity along ``direction``."""
            ra_cross = ra[0] * direction[1] - ra[1] * direction[0]
            rb_cross = rb[0] * direction[1] - rb[1] * direction[0]
            return 1.0 / (
                inv_mass_sum
                + body_a.inv_inertia * ra_cross * ra_cross
                + body_b.inv_inertia * rb_cross * rb_cross
            )

        vel_along_normal = vec2_dot(contact_velocity(), info.normal)
        if vel_along_normal > 0:
            return  # separating
        j = -(1 + restitution) * vel_along_normal * effective_mass(info.normal)
        apply(info.normal, j)

        # Friction impulse along the tangential direction.
        rv = contact_velocity()
        tangent = vec2_sub(rv, vec2_mul(info.normal, vec2_dot(rv, info.normal)))
        tangent_len = vec2_length(tangent)
        if tangent_len > 1e-6:
            tangent = vec2_mul(tangent, 1.0 / tangent_len)
            jt = -vec2_dot(rv, tangent) * effective_mass(tangent)
            apply(tangent, clamp(jt, -j * friction, j * friction))

        # Positional correction (split by inverse mass).
        if info.penetration > 0.001:
            correction = vec2_mul(info.normal, info.penetration * 0.5)
            if not body_a.is_static:
                body_a.position = vec2_sub(
                    body_a.position, vec2_mul(correction, body_a.inv_mass / inv_mass_sum)
                )
                body_a._corners_dirty = True
            if not body_b.is_static:
                body_b.position = vec2_add(
                    body_b.position, vec2_mul(correction, body_b.inv_mass / inv_mass_sum)
                )
                body_b._corners_dirty = True

    # ------------------------------------------------------------------
    # Stepping
    # ------------------------------------------------------------------
    def step(self, dt: float) -> list[CollisionInfo]:
        """
        Advance the world by ``dt`` seconds using the configured substeps.

        All dynamic bodies are integrated, collisions are detected and
        resolved per substep, accumulated forces are cleared once at the
        end, and every contact detected during the step is returned
        (contacts may be reported once per substep).

        Raises
        ------
        ValueError
            If ``dt`` is not positive.
        """
        if not isinstance(dt, (int, float)) or isinstance(dt, bool) or dt <= 0:
            raise ValueError(f"dt must be a positive number of seconds, got {dt!r}.")
        substeps = int(self.config.game.physics_substeps)
        sub_dt = float(dt) / substeps
        all_collisions: list[CollisionInfo] = []

        for _ in range(substeps):
            for body in self.bodies:
                body.integrate(sub_dt)

            # Nothing can touch: fewer than two bodies, or only moving bodies
            # that pass through each other.
            if len(self.bodies) + len(self.static_bodies) < 2 or not (
                self.body_contacts or self.static_bodies
            ):
                continue

            self._build_spatial_hash()
            pairs = self._get_potential_pairs()

            collisions = []
            for a_id, b_id in pairs:
                body_a = self.get_body(a_id)
                body_b = self.get_body(b_id)
                if body_a is None or body_b is None:
                    continue
                if not (self.body_contacts or body_a.is_static or body_b.is_static):
                    continue
                info = self._check_collision(body_a, body_b)
                if info is not None:
                    collisions.append(info)

            collisions.sort(key=lambda c: (c.body_a, c.body_b))
            for info in collisions:
                self._resolve_collision(info)
            all_collisions.extend(collisions)

        # Forces act for the whole step; clear them exactly once.
        for body in self.bodies:
            body.clear_forces()
        return all_collisions

    # ------------------------------------------------------------------
    # Raycasting
    # ------------------------------------------------------------------
    def raycast(
        self,
        origin: Vec2,
        direction: Vec2,
        max_distance: float,
        ignore_body: int | None = None,
    ) -> tuple[bool, float, Vec2, int]:
        """
        Cast a ray and return the first hit.

        Parameters
        ----------
        origin, direction:
            Ray origin and direction (direction is normalised internally;
            a zero direction never hits).
        max_distance:
            Maximum ray length in metres.
        ignore_body:
            Optional body id to skip (e.g. the casting vehicle).

        Returns
        -------
        (hit, distance, hit_point, body_id)
            ``hit`` is ``False`` and ``distance == max_distance`` when
            nothing is hit (``body_id`` is ``-1``).  ``distance`` is in
            metres along the ray.
        """
        if max_distance <= 0:
            raise ValueError(f"max_distance must be > 0, got {max_distance}")
        dir_len = vec2_length(direction)
        if dir_len == 0:
            return False, float(max_distance), vec2_zero(), -1
        direction = vec2_mul(direction, 1.0 / dir_len)

        end_point = vec2_add(origin, vec2_mul(direction, max_distance))
        closest_dist = float(max_distance)
        hit_point = vec2_zero()
        hit_body_id = -1
        hit = False

        for body in self.bodies + self.static_bodies:
            if not body.enabled or body.id == ignore_body:
                continue
            corners = body.get_corners()
            n = len(corners)
            for i in range(n):
                p1 = corners[i]
                p2 = corners[(i + 1) % n]
                intersects, point = line_intersection(origin, end_point, p1, p2)
                if intersects:
                    dist = vec2_distance(origin, point)
                    if dist < closest_dist:
                        closest_dist = dist
                        hit_point = point
                        hit_body_id = body.id
                        hit = True

        return hit, closest_dist, hit_point, hit_body_id
