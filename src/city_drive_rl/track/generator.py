"""
Procedural track generator.

Generates deterministic, validated racing tracks from seeds.  The current
construction builds a closed radial loop (an ellipse modulated by a few
bounded sine harmonics), which is closed and non-self-intersecting by
construction: the radius stays strictly positive at every angle, so the
centerline cannot cross itself.  Complexity gently changes the shape; it
never makes the loop degenerate.

A generated track is only returned as *valid* if it passes geometric
validation: closed loop, length bounds, checkpoint count and spacing, and
an on-road start/finish spawn.  Validation does not prove that every
driving policy can finish every course.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from city_drive_rl.core.math import (
    Vec2,
    angle_difference,
    clamp,
    point_line_distance,
    vec2,
    vec2_add,
    vec2_angle,
    vec2_distance,
    vec2_lerp,
    vec2_mul,
    vec2_normalize,
    vec2_perp,
    vec2_sub,
)
from city_drive_rl.core.random import DeterministicRNG
from city_drive_rl.track.track import Checkpoint, RacingLinePoint, Track, TrackSegment

__all__ = [
    "TrackGeneratorConfig",
    "TrackGenerator",
    "SUPPORTED_THEMES",
]

#: Track themes accepted by :meth:`TrackGenerator.generate`.
SUPPORTED_THEMES: tuple[str, ...] = (
    "asphalt",
    "desert",
    "snow",
    "grassland",
    "neon",
    "industrial",
    "dirt",
)

#: Distance (m) between starting-grid slots; longer than any car preset.
GRID_SPACING = 6.0


@dataclass
class TrackGeneratorConfig:
    """
    Configuration for track generation.

    Attributes
    ----------
    min_complexity, max_complexity:
        Bounds used when complexity is not supplied explicitly (0–1).
    min_road_width, max_road_width:
        Road width range in metres; explicit widths are clamped to it.
    min_track_length, max_track_length:
        Target loop length range in metres; explicit lengths are clamped.
    min_checkpoints, max_checkpoints:
        Bounds on the number of checkpoints generated along the loop.
    max_validation_attempts:
        How many seeded attempts may fail before an invalid track is
        returned (the environment then raises with the validation errors).
    """

    min_complexity: float = 0.2
    max_complexity: float = 0.8
    min_road_width: float = 8.0
    max_road_width: float = 16.0
    min_track_length: float = 400.0
    max_track_length: float = 2000.0
    min_checkpoints: int = 8
    max_checkpoints: int = 24
    max_validation_attempts: int = 10

    def validate(self) -> None:
        """Raise :class:`ValueError` if the configuration is inconsistent."""
        if not 0 <= self.min_complexity <= self.max_complexity <= 1:
            raise ValueError(
                "Expected 0 <= min_complexity <= max_complexity <= 1, got "
                f"{self.min_complexity}..{self.max_complexity}"
            )
        if self.min_road_width <= 0 or self.min_road_width > self.max_road_width:
            raise ValueError(
                f"Road width range must satisfy 0 < min <= max, got "
                f"{self.min_road_width}..{self.max_road_width}"
            )
        if self.min_track_length <= 0 or self.min_track_length > self.max_track_length:
            raise ValueError(
                f"Track length range must satisfy 0 < min <= max, got "
                f"{self.min_track_length}..{self.max_track_length}"
            )
        if self.min_checkpoints < 4 or self.min_checkpoints > self.max_checkpoints:
            raise ValueError(
                "Checkpoint range must satisfy 4 <= min <= max, got "
                f"{self.min_checkpoints}..{self.max_checkpoints}"
            )
        if self.max_validation_attempts < 1:
            raise ValueError(
                f"max_validation_attempts must be >= 1, got {self.max_validation_attempts}"
            )


class TrackGenerator:
    """
    Deterministic procedural track generator.

    Parameters
    ----------
    config:
        Generator configuration (validated on construction).

    Notes
    -----
    Generation randomness comes exclusively from the ``seed`` passed to
    :meth:`generate` (each validation attempt uses
    ``DeterministicRNG(seed, sequence=attempt)``), so two generators with
    the same config always produce the same track for the same seed.
    """

    def __init__(self, config: TrackGeneratorConfig) -> None:
        if not isinstance(config, TrackGeneratorConfig):
            raise TypeError(
                f"config must be a TrackGeneratorConfig, got {type(config).__name__}."
            )
        config.validate()
        self.config = config

    def generate(
        self,
        seed: int | str,
        theme: str = "asphalt",
        complexity: float | None = None,
        road_width: float | None = None,
        length: float | None = None,
    ) -> Track:
        """
        Generate a track from a seed.

        Parameters
        ----------
        seed:
            Deterministic generation seed (int or str).
        theme:
            One of :data:`SUPPORTED_THEMES`.
        complexity:
            Track shape complexity in ``[0, 1]`` (clamped); sampled from
            the config range when ``None``.
        road_width:
            Road width in metres (clamped to the config range); sampled
            when ``None``.
        length:
            Target loop length in metres (clamped to the config range);
            sampled when ``None``.

        Returns
        -------
        Track
            The generated track.  ``track.is_valid`` is ``True`` when all
            geometric checks passed; otherwise ``track.validation_errors``
            describes the failures.

        Raises
        ------
        ValueError
            If ``theme`` is not supported or ``seed`` has an invalid type.
        """
        if not isinstance(seed, (int, np.integer)) and not isinstance(seed, str):
            raise TypeError(
                f"seed must be an int or str, got {type(seed).__name__}."
            )
        if isinstance(seed, (bool, np.bool_)):
            raise TypeError("Boolean values are not valid track seeds.")
        seed = int(seed) if isinstance(seed, np.integer) else seed
        if theme not in SUPPORTED_THEMES:
            raise ValueError(
                f"Unknown track theme {theme!r}. Supported themes: {list(SUPPORTED_THEMES)}"
            )

        track_rng = DeterministicRNG(seed)

        if complexity is None:
            complexity = float(
                track_rng.uniform(self.config.min_complexity, self.config.max_complexity)
            )
        else:
            if not isinstance(complexity, (int, float)) or not math.isfinite(complexity):
                raise ValueError(f"complexity must be a finite number, got {complexity!r}")
            complexity = clamp(float(complexity), 0.0, 1.0)

        if road_width is None:
            road_width = float(
                track_rng.uniform(self.config.min_road_width, self.config.max_road_width)
            )
        else:
            if not isinstance(road_width, (int, float)) or not math.isfinite(road_width):
                raise ValueError(f"road_width must be a finite number, got {road_width!r}")
            road_width = clamp(float(road_width), self.config.min_road_width, self.config.max_road_width)

        if length is None:
            length = float(
                track_rng.uniform(self.config.min_track_length, self.config.max_track_length)
            )
        else:
            if not isinstance(length, (int, float)) or not math.isfinite(length):
                raise ValueError(f"length must be a finite number, got {length!r}")
            length = clamp(float(length), self.config.min_track_length, self.config.max_track_length)

        track: Track | None = None
        for attempt in range(self.config.max_validation_attempts):
            attempt_rng = DeterministicRNG(seed, sequence=attempt)
            track = self._generate_track(attempt_rng, seed, theme, complexity, road_width, length)
            if self._validate_track(track):
                track.is_valid = True
                return track
            track.validation_errors.append(f"Attempt {attempt + 1} failed validation")

        assert track is not None  # max_validation_attempts >= 1 (validated)
        track.is_valid = False
        return track

    def _generate_track(
        self,
        rng: DeterministicRNG,
        seed: int | str,
        theme: str,
        complexity: float,
        road_width: float,
        target_length: float,
    ) -> Track:
        track = Track(
            seed=seed,
            theme=theme,
            complexity=complexity,
            road_width=road_width,
            length=target_length,
        )

        centerline = self._generate_centerline(rng, target_length, complexity)
        centerline = self._close_loop(centerline)

        track.centerline = centerline
        track.total_length = self._calculate_length(centerline)
        track.segments = self._build_segments(centerline, road_width)
        track.left_boundary, track.right_boundary = self._build_boundaries(centerline, road_width)
        track.checkpoints = self._generate_checkpoints(centerline, road_width)
        track.racing_line = self._generate_racing_line(centerline, road_width)
        track.start_positions, track.start_angles = self._generate_spawn_positions(
            centerline, road_width, track.checkpoints[0] if track.checkpoints else None
        )
        track.theme_data = self._get_theme_data(theme)
        return track

    def _generate_centerline(
        self, rng: DeterministicRNG, target_length: float, complexity: float
    ) -> list[Vec2]:
        """
        Generate a smooth, closed polar loop.

        An ellipse gives a natural driving line; Ramanujan's perimeter
        approximation makes the generated length close to the requested
        target before bounded shape variations are applied.  The summed
        radial amplitude stays below ``0.12``, so the radius remains
        strictly positive and the loop cannot intersect itself.
        """
        samples = 160
        complexity = clamp(complexity, 0.0, 1.0)

        aspect_x, aspect_y = 1.18, 0.86
        perimeter_factor = math.pi * (
            3.0 * (aspect_x + aspect_y)
            - math.sqrt((3.0 * aspect_x + aspect_y) * (aspect_x + 3.0 * aspect_y))
        )
        radius = max(1.0, target_length / perimeter_factor)

        # Seed selects both shape frequency and phase.
        phases = [rng.uniform(0.0, 2.0 * math.pi) for _ in range(3)]
        max_lobes = 3 + int(2.0 * complexity)
        lobes = int(rng.integers(2, max_lobes + 1))
        primary_amp = 0.035 + 0.035 * complexity
        secondary_amp = 0.015 + 0.020 * complexity
        tertiary_amp = 0.005 + 0.005 * complexity

        points: list[Vec2] = []
        for i in range(samples + 1):
            theta = 2.0 * math.pi * i / samples
            radial = (
                1.0
                + primary_amp * math.sin(lobes * theta + phases[0])
                + secondary_amp * math.sin((lobes + 2) * theta + phases[1])
                + tertiary_amp * math.sin((lobes + 3) * theta + phases[2])
            )
            x = radius * aspect_x * radial * math.cos(theta)
            y = radius * aspect_y * radial * math.sin(theta)
            points.append(vec2(x, y))

        # Exact closure avoids microscopic gaps from floating-point trig.
        points[-1] = points[0].copy()
        return points

    def _close_loop(self, points: list[Vec2]) -> list[Vec2]:
        """Ensure the centerline forms a closed loop (first point == last)."""
        if len(points) < 4:
            return points
        start = points[0]
        end = points[-1]
        gap = vec2_distance(start, end)
        if gap < 5.0:
            points[-1] = start
            return points

        # Bridge any remaining gap with a cubic Bezier.
        num_segments = max(3, int(gap / 20.0))
        start_dir = vec2_normalize(vec2_sub(points[1], points[0]))
        end_dir = vec2_normalize(vec2_sub(points[-1], points[-2]))
        p0, p3 = end, start
        handle_len = gap * 0.4
        p1 = vec2_add(end, vec2_mul(end_dir, handle_len))
        p2 = vec2_add(start, vec2_mul(vec2_mul(start_dir, -1.0), handle_len))

        for i in range(1, num_segments):
            t = i / num_segments
            mt = 1.0 - t
            point = vec2_add(
                vec2_add(
                    vec2_add(
                        vec2_mul(p0, mt**3),
                        vec2_mul(p1, 3 * mt**2 * t),
                    ),
                    vec2_mul(p2, 3 * mt * t**2),
                ),
                vec2_mul(p3, t**3),
            )
            points.append(point)

        points[-1] = start
        return points

    def _calculate_length(self, points: list[Vec2]) -> float:
        """Polyline length in metres."""
        length = 0.0
        for i in range(len(points) - 1):
            length += vec2_distance(points[i], points[i + 1])
        return length

    def _build_segments(
        self, centerline: list[Vec2], road_width: float
    ) -> list[TrackSegment]:
        """Build road segments (with boundaries and rough corner tags)."""
        segments: list[TrackSegment] = []
        for i in range(len(centerline) - 1):
            start = centerline[i]
            end = centerline[i + 1]
            direction = vec2_normalize(vec2_sub(end, start))
            perp = vec2_perp(direction)

            left_start = vec2_add(start, vec2_mul(perp, road_width * 0.5))
            left_end = vec2_add(end, vec2_mul(perp, road_width * 0.5))
            right_start = vec2_sub(start, vec2_mul(perp, road_width * 0.5))
            right_end = vec2_sub(end, vec2_mul(perp, road_width * 0.5))

            seg_type = "straight"
            corner_radius = 0.0
            corner_direction = 0
            if 0 < i < len(centerline) - 2:
                prev_dir = vec2_normalize(vec2_sub(centerline[i], centerline[i - 1]))
                next_dir = vec2_normalize(vec2_sub(centerline[i + 2], centerline[i + 1]))
                angle_change = angle_difference(vec2_angle(prev_dir), vec2_angle(next_dir))
                if abs(angle_change) > 0.2:
                    seg_type = "corner"
                    sin_half = math.sin(angle_change / 2)
                    corner_radius = (
                        road_width / (2 * abs(sin_half)) if abs(sin_half) > 0.01 else 50.0
                    )
                    corner_direction = 1 if angle_change > 0 else -1

            segments.append(
                TrackSegment(
                    start=start,
                    end=end,
                    width=road_width,
                    left_boundary=(left_start, left_end),
                    right_boundary=(right_start, right_end),
                    segment_type=seg_type,
                    corner_radius=corner_radius,
                    corner_direction=corner_direction,
                )
            )
        return segments

    def _build_boundaries(
        self, centerline: list[Vec2], road_width: float
    ) -> tuple[list[Vec2], list[Vec2]]:
        """Build left/right boundary polylines offset by half the road width."""
        left: list[Vec2] = []
        right: list[Vec2] = []
        half_width = road_width * 0.5

        for i in range(len(centerline) - 1):
            start = centerline[i]
            end = centerline[i + 1]
            direction = vec2_normalize(vec2_sub(end, start))
            perp = vec2_perp(direction)
            left.append(vec2_add(start, vec2_mul(perp, half_width)))
            right.append(vec2_sub(start, vec2_mul(perp, half_width)))

        if len(centerline) > 1:
            last = centerline[-1]
            prev = centerline[-2]
            direction = vec2_normalize(vec2_sub(last, prev))
            perp = vec2_perp(direction)
            left.append(vec2_add(last, vec2_mul(perp, half_width)))
            right.append(vec2_sub(last, vec2_mul(perp, half_width)))
        return left, right

    def _generate_checkpoints(
        self, centerline: list[Vec2], road_width: float
    ) -> list[Checkpoint]:
        """
        Place checkpoints at roughly even arc-length spacing along the loop.

        Checkpoint 0 sits on the start/finish line; the gate direction is
        the local centerline direction so forward crossing can be tested
        with :meth:`~city_drive_rl.track.track.Checkpoint.crossed_by`.
        """
        checkpoints: list[Checkpoint] = []
        total_length = self._calculate_length(centerline)
        desired_count = int(round(total_length / 60.0))
        desired_count = max(
            self.config.min_checkpoints,
            min(self.config.max_checkpoints, desired_count),
        )
        target_spacing = total_length / (desired_count + 0.5)
        accumulated = 0.0

        for i in range(len(centerline) - 1):
            seg_len = vec2_distance(centerline[i], centerline[i + 1])
            accumulated += seg_len
            if accumulated >= target_spacing or i == len(centerline) - 2:
                pos = centerline[i]
                if i < len(centerline) - 1:
                    direction = vec2_normalize(vec2_sub(centerline[i + 1], centerline[i]))
                else:
                    direction = vec2_normalize(vec2_sub(centerline[i], centerline[i - 1]))
                checkpoints.append(
                    Checkpoint(
                        position=pos,
                        direction=direction,
                        width=road_width * 1.2,
                        index=len(checkpoints),
                        is_start_finish=(len(checkpoints) == 0),
                    )
                )
                accumulated -= target_spacing

        # Never emit fewer than four gates (subdivide as a last resort).
        while len(checkpoints) < 4:
            new_checkpoints: list[Checkpoint] = []
            for i in range(len(checkpoints)):
                new_checkpoints.append(checkpoints[i])
                if i < len(checkpoints) - 1:
                    mid_pos = vec2_lerp(
                        checkpoints[i].position, checkpoints[i + 1].position, 0.5
                    )
                    mid_dir = vec2_normalize(
                        vec2_add(checkpoints[i].direction, checkpoints[i + 1].direction)
                    )
                    new_checkpoints.append(
                        Checkpoint(
                            position=mid_pos,
                            direction=mid_dir,
                            width=road_width * 1.2,
                            index=len(new_checkpoints),
                        )
                    )
            if len(checkpoints) == len(new_checkpoints):
                break
            checkpoints = new_checkpoints

        for i, cp in enumerate(checkpoints):
            cp.index = i
            cp.is_start_finish = i == 0
        return checkpoints

    def _generate_racing_line(
        self, centerline: list[Vec2], road_width: float
    ) -> list[RacingLinePoint]:
        """Generate a racing line that hugs corner interiors with target speeds."""
        racing_line: list[RacingLinePoint] = []
        half_width = road_width * 0.5

        for i in range(len(centerline)):
            pos = centerline[i]
            if i < len(centerline) - 1:
                direction = vec2_normalize(vec2_sub(centerline[i + 1], centerline[i]))
            else:
                direction = vec2_normalize(vec2_sub(centerline[i], centerline[i - 1]))

            curvature = 0.0
            if 0 < i < len(centerline) - 1:
                prev_dir = vec2_normalize(vec2_sub(centerline[i], centerline[i - 1]))
                next_dir = vec2_normalize(vec2_sub(centerline[i + 1], centerline[i]))
                angle_change = angle_difference(vec2_angle(prev_dir), vec2_angle(next_dir))
                seg_len = (
                    vec2_distance(centerline[i - 1], centerline[i])
                    + vec2_distance(centerline[i], centerline[i + 1])
                ) * 0.5
                if seg_len > 0:
                    curvature = abs(angle_change) / seg_len

            offset = 0.0
            if curvature > 0.01 and i > 0:
                to_prev = vec2_normalize(vec2_sub(centerline[i - 1], pos))
                cross = to_prev[0] * direction[1] - to_prev[1] * direction[0]
                offset = -cross * half_width * 0.6 * min(1.0, curvature * 20.0)

            line_pos = vec2_add(pos, vec2_mul(vec2_perp(direction), offset))

            if curvature > 0:
                target_speed = min(
                    50.0, math.sqrt(9.81 * road_width * 0.5 / max(curvature, 0.001))
                )
            else:
                target_speed = 60.0

            racing_line.append(
                RacingLinePoint(
                    position=line_pos,
                    direction=direction,
                    target_speed=target_speed,
                    curvature=curvature,
                )
            )
        return racing_line

    def _generate_spawn_positions(
        self,
        centerline: list[Vec2],
        road_width: float,
        start_checkpoint: Checkpoint | None,
    ) -> tuple[list[Vec2], list[float]]:
        """
        Generate a staggered starting grid behind the start/finish gate.

        Slot 0 (the training car) sits 5 m straight behind the gate.  The
        other slots follow the centerline ``GRID_SPACING`` metres apart, so
        cars never start overlapping, and face the local track direction.
        """
        positions: list[Vec2] = []
        angles: list[float] = []

        if start_checkpoint:
            lateral_spacing = min(1.5, max(0.5, road_width * 0.18))
            offsets = [
                0.0,
                -lateral_spacing,
                lateral_spacing,
                -2.0 * lateral_spacing,
                2.0 * lateral_spacing,
            ]
            loop = np.asarray(centerline[:-1])  # the last point repeats the first
            gate = int(np.argmin(np.sum((loop - start_checkpoint.position) ** 2, axis=1)))
            for i, offset in enumerate(offsets):
                if i == 0:
                    direction = start_checkpoint.direction
                    point = vec2_sub(start_checkpoint.position, vec2_mul(direction, 5.0))
                else:
                    point, direction = self._point_behind(centerline, gate, 5.0 + i * GRID_SPACING)
                positions.append(vec2_add(point, vec2_mul(vec2_perp(direction), offset)))
                angles.append(vec2_angle(direction))
        else:
            for i in range(5):
                positions.append(vec2(float(i * GRID_SPACING), 0.0))
                angles.append(0.0)
        return positions, angles

    @staticmethod
    def _point_behind(centerline: list[Vec2], index: int, distance: float) -> tuple[Vec2, Vec2]:
        """
        Point and forward direction ``distance`` metres back along the loop
        from centerline point ``index``.
        """
        count = len(centerline) - 1  # the last point repeats the first
        direction = vec2_normalize(vec2_sub(centerline[index + 1], centerline[index]))
        remaining = distance
        for _ in range(count):
            current, previous = centerline[index], centerline[(index - 1) % count]
            step = vec2_distance(previous, current)
            if step > 0.0:
                direction = vec2_normalize(vec2_sub(current, previous))
                if step >= remaining:
                    return vec2_lerp(current, previous, remaining / step), direction
            remaining -= step
            index = (index - 1) % count
        return centerline[index], direction

    @staticmethod
    def _get_theme_data(theme: str) -> dict[str, Any]:
        """
        Return surface friction data for a supported theme.

        ``offroad_surface`` names the grip-modifier key the vehicle uses
        when it leaves the road (see ``VehicleConfig.surface_grip_modifiers``).
        """
        themes: dict[str, dict[str, Any]] = {
            "asphalt": {
                "surface_friction": 1.0,
                "offroad_friction": 0.3,
                "offroad_surface": "asphalt_offroad",
            },
            "desert": {
                "surface_friction": 0.85,
                "offroad_friction": 0.25,
                "offroad_surface": "desert_offroad",
            },
            "snow": {
                "surface_friction": 0.4,
                "offroad_friction": 0.15,
                "offroad_surface": "snow_offroad",
            },
            "grassland": {
                "surface_friction": 0.9,
                "offroad_friction": 0.35,
                "offroad_surface": "grassland_offroad",
            },
            "neon": {
                "surface_friction": 1.1,
                "offroad_friction": 0.2,
                "offroad_surface": "neon_offroad",
            },
            "industrial": {
                "surface_friction": 1.0,
                "offroad_friction": 0.3,
                "offroad_surface": "industrial_offroad",
            },
            "dirt": {
                "surface_friction": 0.7,
                "offroad_friction": 0.5,
                "offroad_surface": "dirt_offroad",
            },
        }
        if theme not in themes:
            raise ValueError(
                f"Unknown track theme {theme!r}. Supported themes: {list(themes)}"
            )
        return dict(themes[theme])

    def _validate_track(self, track: Track) -> bool:
        """
        Validate the geometric properties the simulation depends on.

        Checks: closed loop, length bounds, checkpoint count and spacing,
        and an on-road spawn for the player grid slot.
        """
        errors: list[str] = []

        if len(track.centerline) < 4:
            errors.append("Centerline too short")
        else:
            start = track.centerline[0]
            end = track.centerline[-1]
            if vec2_distance(start, end) > 1.0:
                errors.append("Track does not form closed loop")

        if track.total_length < self.config.min_track_length * 0.5:
            errors.append(f"Track too short: {track.total_length:.1f}m")
        if track.total_length > self.config.max_track_length * 1.5:
            errors.append(f"Track too long: {track.total_length:.1f}m")

        if len(track.checkpoints) < self.config.min_checkpoints:
            errors.append(f"Too few checkpoints: {len(track.checkpoints)}")
        elif track.checkpoints:
            nominal_gap = track.total_length / len(track.checkpoints)
            max_gap = max(track.road_width * 10, nominal_gap * 1.5)
            for i, cp in enumerate(track.checkpoints):
                next_cp = track.checkpoints[(i + 1) % len(track.checkpoints)]
                dist = vec2_distance(cp.position, next_cp.position)
                if dist > max_gap:
                    errors.append(
                        f"Checkpoint {i} to {next_cp.index} too far: {dist:.1f}m"
                    )

        if len(track.start_positions) < 1:
            errors.append("No valid spawn positions")
        elif len(track.centerline) >= 2:
            spawn = track.start_positions[0]
            spawn_distance = min(
                point_line_distance(spawn, track.centerline[i], track.centerline[i + 1])
                for i in range(len(track.centerline) - 1)
            )
            if spawn_distance > track.road_width * 0.5:
                errors.append(
                    f"Training spawn outside road: {spawn_distance:.2f}m from centerline"
                )

        track.validation_errors = errors
        return len(errors) == 0
