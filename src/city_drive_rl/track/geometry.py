"""
Vectorised geometric queries on a closed track.

Used by the environment (progress, observations, road-edge sensors) and the
scripted NPC drivers.  Positions along the loop are described by ``s``, the arc
length from the first centerline point.  "Right" means the heading rotated by
+90 degrees, the direction positive steering turns towards.
"""

from __future__ import annotations

import numpy as np

from city_drive_rl.track.track import Track

__all__ = ["TrackGeometry"]


def _closed_edges(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Segment starts and vectors of a polyline, closed into a loop."""
    if np.linalg.norm(points[0] - points[-1]) > 1e-9:
        points = np.vstack([points, points[:1]])
    return points[:-1], np.diff(points, axis=0)


class TrackGeometry:
    """
    Precomputed arrays for one :class:`~city_drive_rl.track.track.Track`.

    Raises
    ------
    ValueError
        If the centerline has fewer than three distinct points.
    """

    def __init__(self, track: Track) -> None:
        points = np.asarray(track.centerline, dtype=np.float64)
        if len(points) > 1 and np.allclose(points[0], points[-1]):
            points = points[:-1]
        if len(points) < 3:
            raise ValueError("TrackGeometry needs at least 3 distinct centerline points.")

        self.points = points
        self.segments = np.roll(points, -1, axis=0) - points
        self.lengths = np.maximum(np.linalg.norm(self.segments, axis=1), 1e-9)
        self.tangents = self.segments / self.lengths[:, None]
        self.segment_s = np.concatenate([[0.0], np.cumsum(self.lengths)[:-1]])
        self.length = float(self.lengths.sum())

        # Signed curvature at each point; positive when the road turns right.
        headings = np.arctan2(self.tangents[:, 1], self.tangents[:, 0])
        turn = np.angle(np.exp(1j * (headings - np.roll(headings, 1))))
        self.curvatures = turn / (0.5 * (self.lengths + np.roll(self.lengths, 1)))

        # The racing line has one point per centerline point.
        if len(track.racing_line) >= len(points):
            self.racing_line = np.array(
                [p.position for p in track.racing_line[: len(points)]], dtype=np.float64
            )
        else:
            self.racing_line = points

        edges = [
            _closed_edges(np.asarray(boundary, dtype=np.float64))
            for boundary in (track.left_boundary, track.right_boundary)
            if len(boundary) >= 2
        ]
        self.edge_starts = np.vstack([e[0] for e in edges]) if edges else np.zeros((0, 2))
        self.edge_vectors = np.vstack([e[1] for e in edges]) if edges else np.zeros((0, 2))

    # ------------------------------------------------------------------
    # Arc-length queries
    # ------------------------------------------------------------------
    def difference(self, s_to: float | np.ndarray, s_from: float) -> float | np.ndarray:
        """Signed shortest arc distance from ``s_from`` to ``s_to``."""
        half = 0.5 * self.length
        return (s_to - s_from + half) % self.length - half

    def project(
        self, position: np.ndarray, near: float | None = None, window: float = 30.0
    ) -> tuple[float, float]:
        """
        ``(s, lateral)`` of the centerline point closest to ``position``.

        ``lateral`` is positive to the right of the direction of travel.  With
        ``near``, only points within ``window`` metres of arc length from it
        are considered, which keeps a moving car's progress continuous.
        """
        relative = np.asarray(position, dtype=np.float64) - self.points
        fraction = np.clip(
            np.einsum("ij,ij->i", relative, self.segments) / self.lengths**2, 0.0, 1.0
        )
        offset = relative - fraction[:, None] * self.segments
        distance = np.einsum("ij,ij->i", offset, offset)
        s = self.segment_s + fraction * self.lengths
        if near is not None:
            distance = np.where(np.abs(self.difference(s, near)) <= window, distance, np.inf)
        i = int(np.argmin(distance))
        tangent = self.tangents[i]
        lateral = tangent[0] * offset[i, 1] - tangent[1] * offset[i, 0]
        return float(s[i] % self.length), float(lateral)

    def distance(self, position: np.ndarray) -> float:
        """Distance from ``position`` to the nearest point of the centerline."""
        relative = np.asarray(position, dtype=np.float64) - self.points
        fraction = np.clip(
            np.einsum("ij,ij->i", relative, self.segments) / self.lengths**2, 0.0, 1.0
        )
        offset = relative - fraction[:, None] * self.segments
        return float(np.sqrt(np.einsum("ij,ij->i", offset, offset).min()))

    def _locate(self, s: float) -> tuple[int, int, float]:
        s %= self.length
        i = int(np.searchsorted(self.segment_s, s, side="right")) - 1
        fraction = (s - self.segment_s[i]) / self.lengths[i]
        return i, (i + 1) % len(self.points), float(fraction)

    def point_at(self, s: float) -> np.ndarray:
        """Centerline position at ``s``."""
        i, j, t = self._locate(s)
        return self.points[i] + t * (self.points[j] - self.points[i])

    def tangent_at(self, s: float) -> np.ndarray:
        """Unit direction of travel at ``s``."""
        return self.tangents[self._locate(s)[0]]

    def racing_point_at(self, s: float) -> np.ndarray:
        """Racing-line position at ``s``."""
        i, j, t = self._locate(s)
        return self.racing_line[i] + t * (self.racing_line[j] - self.racing_line[i])

    def curvature_at(self, s: float) -> float:
        """Signed curvature (1/m) at ``s``."""
        i, j, t = self._locate(s)
        return float((1.0 - t) * self.curvatures[i] + t * self.curvatures[j])

    def speed_limit(
        self, s: float, lateral_accel: float, decel: float, top_speed: float
    ) -> float:
        """
        Highest speed at ``s`` from which every corner ahead can still be taken
        with ``lateral_accel``, braking at ``decel`` (both m/s²).
        """
        horizon = top_speed * top_speed / (2.0 * decel)
        ahead = (self.segment_s - s) % self.length
        near = ahead <= horizon
        corner = lateral_accel / np.maximum(np.abs(self.curvatures[near]), 1e-6)
        braking = np.sqrt(corner + 2.0 * decel * ahead[near])
        here = np.sqrt(lateral_accel / max(abs(self.curvature_at(s)), 1e-6))
        return float(min(top_speed, here, braking.min(initial=np.inf)))

    # ------------------------------------------------------------------
    # Sensors
    # ------------------------------------------------------------------
    def ray_distances(
        self, origin: np.ndarray, angles: np.ndarray, max_distance: float
    ) -> np.ndarray:
        """Distance to the nearest road edge along each ray, capped at ``max_distance``."""
        angles = np.asarray(angles, dtype=np.float64)
        if not len(self.edge_starts):
            return np.full(len(angles), float(max_distance))
        dx, dy = np.cos(angles)[:, None], np.sin(angles)[:, None]
        ax, ay = (self.edge_starts - np.asarray(origin, dtype=np.float64)).T
        ex, ey = self.edge_vectors.T
        denominator = dx * ey - dy * ex
        with np.errstate(divide="ignore", invalid="ignore"):
            along_ray = (ax * ey - ay * ex) / denominator
            along_edge = (ax * dy - ay * dx) / denominator
        hit = (
            (np.abs(denominator) > 1e-12)
            & (along_ray >= 0.0)
            & (along_edge >= 0.0)
            & (along_edge <= 1.0)
        )
        nearest = np.where(hit, along_ray, np.inf).min(axis=1)
        return np.minimum(nearest, float(max_distance))
