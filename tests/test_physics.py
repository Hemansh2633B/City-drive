"""Physics engine invariants: stepping, force handling, bodies, raycasts."""

from __future__ import annotations

import numpy as np
import pytest

from city_drive_rl.core.config import load_config
from city_drive_rl.core.math import (
    circle_rect_intersection,
    closest_point_on_segment,
    line_intersection,
    point_line_distance,
    rect_rect_intersection,
    sat_collision,
    vec2,
    vec2_zero,
)
from city_drive_rl.core.physics import (
    PhysicsMaterial,
    PhysicsWorld,
    RigidBody,
)
from city_drive_rl.core.random import DeterministicRNG


@pytest.fixture
def world():
    config = load_config()
    return PhysicsWorld(config, DeterministicRNG(1234))


def test_step_rejects_non_positive_dt(world):
    body = RigidBody(mass=1000.0, width=2.0, height=4.0, position=vec2(0.0, 0.0))
    world.add_body(body)
    with pytest.raises(ValueError, match="dt"):
        world.step(0.0)
    with pytest.raises(ValueError, match="dt"):
        world.step(-0.01)


def test_forces_are_cleared_after_each_step(world):
    body = RigidBody(mass=1000.0, width=2.0, height=4.0, position=vec2(0.0, 0.0))
    world.add_body(body)

    body.apply_force(vec2(500.0, 0.0))
    assert not np.allclose(body.force, vec2_zero())
    world.step(0.016)
    # Cleared once at the end of the step: the next step must not
    # re-apply the previous step's force.
    assert np.allclose(body.force, vec2_zero())
    assert body.torque == 0.0

    world.step(0.016)
    assert np.allclose(body.force, vec2_zero())


def test_static_bodies_ignore_impulses():
    wall = RigidBody(
        mass=0.0, width=10.0, height=1.0, position=vec2(0.0, 0.0), is_static=True
    )
    wall.apply_impulse(vec2(1000.0, 0.0))
    assert np.allclose(wall.velocity, vec2_zero())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 0.0},
        {"height": -1.0},
        {"width": -2.0, "height": 4.0},
    ],
)
def test_rigidBody_rejects_invalid_dimensions(kwargs):
    with pytest.raises(ValueError, match="width/height"):
        RigidBody(mass=1000.0, **kwargs)


def test_zero_mass_becomes_static():
    body = RigidBody(mass=0.0, width=2.0, height=4.0, position=vec2(0.0, 0.0))
    assert body.is_static
    assert body.inv_mass == 0.0


def test_overlapping_bodies_report_collision(world):
    a = RigidBody(mass=1000.0, width=2.0, height=4.0, position=vec2(0.0, 0.0))
    b = RigidBody(mass=1000.0, width=2.0, height=4.0, position=vec2(1.0, 0.0))
    world.add_body(a)
    world.add_body(b)
    collisions = world.step(0.016)
    assert collisions, "overlapping bodies must collide"


def _kinetic_energy(body):
    return 0.5 * body.mass * float(body.velocity @ body.velocity) + 0.5 * (
        body.inertia * body.angular_velocity**2
    )


def test_collisions_never_add_energy(world):
    """Friction once ignored rotation in its effective mass and overshot."""
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(200):
        world.clear()
        a = RigidBody(mass=1000.0, width=4.5, height=1.8, position=vec2(0.0, 0.0))
        b = RigidBody(
            mass=1000.0, width=4.5, height=1.8,
            position=vec2(*rng.uniform([2.0, -2.0], [4.6, 2.0])),
        )
        for body, speed in ((a, 25.0), (b, 18.0)):
            world.add_body(body)
            body.angle = float(rng.uniform(-0.3, 0.3))
            body.velocity = vec2(speed, rng.uniform(-3.0, 3.0))
            body.angular_velocity = float(rng.uniform(-1.0, 1.0))
        before = _kinetic_energy(a) + _kinetic_energy(b)
        momentum = a.velocity + b.velocity
        for info in world.step(1e-6):
            checked += 1
            assert _kinetic_energy(a) + _kinetic_energy(b) <= before * (1 + 1e-6)
            assert np.allclose(a.velocity + b.velocity, momentum)
    assert checked > 50


def test_raycast_hits_and_misses(world):
    wall = RigidBody(
        mass=0.0, width=10.0, height=1.0, position=vec2(0.0, 10.0), is_static=True
    )
    world.add_body(wall)

    hit, dist, point, body_id = world.raycast(vec2(0.0, 0.0), vec2(0.0, 1.0), 20.0)
    assert hit
    assert 0.0 < dist < 20.0
    assert body_id == wall.id
    assert point[1] == pytest.approx(9.5, abs=1.0)

    miss, miss_dist, _, _ = world.raycast(vec2(0.0, 0.0), vec2(0.0, -1.0), 20.0)
    assert not miss
    assert miss_dist == pytest.approx(20.0)


def test_circle_rect_and_rect_rect_helpers():
    # Circle at the origin (r=2) vs a rectangle spanning x in [1, 3].
    assert circle_rect_intersection(0.0, 0.0, 2.0, 1.0, -1.0, 2.0, 2.0)
    # Same rectangle, smaller circle: no overlap.
    assert not circle_rect_intersection(0.0, 0.0, 0.5, 1.0, -1.0, 2.0, 2.0)

    assert rect_rect_intersection(0.0, 0.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0)
    assert not rect_rect_intersection(0.0, 0.0, 2.0, 2.0, 5.0, 5.0, 2.0, 2.0)


def test_sat_collision_detects_overlap():
    square = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    other = square + np.array([0.5, 0.0])
    collided, normal, depth = sat_collision(square, other)
    assert collided
    assert depth > 0.0
    assert np.isfinite(normal).all()

    far = square + np.array([10.0, 0.0])
    collided_far, _, _ = sat_collision(square, far)
    assert not collided_far


def test_segment_distance_helpers():
    start, end = vec2(0.0, 0.0), vec2(10.0, 0.0)
    assert point_line_distance(vec2(5.0, 3.0), start, end) == pytest.approx(3.0)
    closest = closest_point_on_segment(vec2(15.0, 2.0), start, end)
    assert np.allclose(closest, vec2(10.0, 0.0))

    hit, point = line_intersection(vec2(0.0, 0.0), vec2(10.0, 0.0), vec2(5.0, -5.0), vec2(5.0, 5.0))
    assert hit
    assert np.allclose(point, vec2(5.0, 0.0))

    miss, _ = line_intersection(vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0), vec2(1.0, 1.0))
    assert not miss


def test_material_validation():
    with pytest.raises((ValueError, TypeError)):
        PhysicsMaterial(friction=-1.0, restitution=0.1)
