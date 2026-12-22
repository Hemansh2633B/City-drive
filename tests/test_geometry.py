"""TrackGeometry queries, checked on a circular track with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from city_drive_rl.track.geometry import TrackGeometry
from city_drive_rl.track.track import Track

RADIUS = 50.0
WIDTH = 8.0


def circle(radius: float) -> list[np.ndarray]:
    angles = np.linspace(0.0, 2.0 * np.pi, 361)
    return [np.array([radius * np.cos(a), radius * np.sin(a)]) for a in angles]


@pytest.fixture(scope="module")
def geometry():
    track = Track(seed=0, theme="asphalt", complexity=0.0, road_width=WIDTH, length=314.0)
    track.centerline = circle(RADIUS)
    # Travelling counter-clockwise, "right" (+90 degrees) points to the centre.
    track.left_boundary = circle(RADIUS + WIDTH / 2)
    track.right_boundary = circle(RADIUS - WIDTH / 2)
    return TrackGeometry(track)


def test_length_curvature_and_tangent(geometry):
    assert geometry.length == pytest.approx(2 * np.pi * RADIUS, rel=1e-4)
    assert geometry.curvature_at(10.0) == pytest.approx(1 / RADIUS, rel=1e-3)
    quarter = geometry.length / 4
    np.testing.assert_allclose(geometry.tangent_at(quarter), [-1.0, 0.0], atol=0.02)


def test_projection_returns_arc_length_and_signed_offset(geometry):
    s, lateral = geometry.project(np.array([0.0, RADIUS - 2.0]))
    assert s == pytest.approx(geometry.length / 4, abs=0.5)
    assert lateral == pytest.approx(2.0, abs=0.01)  # towards the centre is right
    s, lateral = geometry.project(np.array([RADIUS + 3.0, 0.1]))
    assert lateral == pytest.approx(-3.0, abs=0.01)


def test_projection_near_stays_continuous(geometry):
    # The point across the circle is closer to the far side of the loop.
    s, _ = geometry.project(np.array([-10.0, 0.0]), near=0.0, window=20.0)
    assert abs(geometry.difference(s, 0.0)) <= 20.0 + 1e-6
    assert geometry.difference(1.0, geometry.length - 1.0) == pytest.approx(2.0)


def test_speed_limit_follows_the_corner(geometry):
    assert geometry.speed_limit(0.0, 8.0, 9.0, top_speed=60.0) == pytest.approx(20.0, rel=1e-3)
    assert geometry.speed_limit(0.0, 8.0, 9.0, top_speed=10.0) == 10.0


def test_ray_distances_hit_the_road_edges(geometry):
    position = np.array([RADIUS, 0.0])
    heading = np.pi / 2  # counter-clockwise
    angles = heading + np.array([np.pi / 2, -np.pi / 2, 0.0])
    right, left, ahead = geometry.ray_distances(position, angles, 100.0)
    assert right == pytest.approx(WIDTH / 2, abs=0.01)
    assert left == pytest.approx(WIDTH / 2, abs=0.01)
    assert ahead == pytest.approx(np.sqrt((RADIUS + WIDTH / 2) ** 2 - RADIUS**2), abs=0.05)
    assert geometry.ray_distances(position, angles, 1.0).tolist() == [1.0, 1.0, 1.0]
