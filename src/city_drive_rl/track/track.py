"""
Track Representation

Data structures for tracks, checkpoints, racing lines, and track boundaries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from city_drive_rl.core.math import (
    Vec2,
    vec2,
    vec2_add,
    vec2_angle,
    vec2_mul,
    vec2_normalize,
    vec2_perp,
    vec2_sub,
)

__all__ = ["TrackSegment", "Checkpoint", "RacingLinePoint", "Track"]


@dataclass
class TrackSegment:
    """A segment of the track centerline."""
    start: Vec2
    end: Vec2
    width: float
    left_boundary: tuple[Vec2, Vec2]  # (start, end)
    right_boundary: tuple[Vec2, Vec2]  # (start, end)
    segment_type: str = "straight"  # "straight", "corner", "hairpin", "chicane", "s_curve"
    corner_radius: float = 0.0
    corner_direction: int = 0  # -1 for left, 1 for right


def _segment_from_dict(data: dict[str, Any]) -> TrackSegment:
    """Rebuild a segment, deriving its boundaries from the centerline and width."""
    start = vec2(data['start'][0], data['start'][1])
    end = vec2(data['end'][0], data['end'][1])
    offset = vec2_mul(vec2_perp(vec2_normalize(vec2_sub(end, start))), data['width'] * 0.5)
    return TrackSegment(
        start=start,
        end=end,
        width=data['width'],
        left_boundary=(vec2_add(start, offset), vec2_add(end, offset)),
        right_boundary=(vec2_sub(start, offset), vec2_sub(end, offset)),
        segment_type=data['type'],
        corner_radius=data['corner_radius'],
        corner_direction=data['corner_direction'],
    )


@dataclass
class Checkpoint:
    """Race checkpoint with position and direction."""
    position: Vec2
    direction: Vec2  # Normalized direction vector
    width: float
    index: int
    is_start_finish: bool = False

    def get_bounds(self) -> tuple[Vec2, Vec2]:
        """Get the two endpoints of the checkpoint line."""
        half_width = self.width * 0.5
        perp = vec2_perp(self.direction)
        left = vec2_add(self.position, vec2_mul(perp, half_width))
        right = vec2_sub(self.position, vec2_mul(perp, half_width))
        return left, right

    def contains_point(self, point: Vec2) -> bool:
        """Check whether a point lies in the checkpoint's forward gate region."""
        to_point = vec2_sub(point, self.position)
        forward_distance = (
            to_point[0] * self.direction[0]
            + to_point[1] * self.direction[1]
        )
        perpendicular = vec2_perp(self.direction)
        lateral_distance = abs(
            to_point[0] * perpendicular[0]
            + to_point[1] * perpendicular[1]
        )
        return forward_distance >= 0.0 and lateral_distance <= self.width * 0.5

    def crossed_by(self, previous_point: Vec2, current_point: Vec2) -> bool:
        """Return true only when a movement segment crosses the gate forward."""
        previous_offset = vec2_sub(previous_point, self.position)
        current_offset = vec2_sub(current_point, self.position)
        previous_side = (
            previous_offset[0] * self.direction[0]
            + previous_offset[1] * self.direction[1]
        )
        current_side = (
            current_offset[0] * self.direction[0]
            + current_offset[1] * self.direction[1]
        )

        # Require movement from behind the line to the forward side.
        if previous_side > 0.0 or current_side < 0.0:
            return False

        travel = current_side - previous_side
        if travel <= 1e-9:
            return False
        fraction = -previous_side / travel
        crossing = vec2_add(
            previous_point,
            vec2_mul(vec2_sub(current_point, previous_point), fraction)
        )
        lateral = vec2_sub(crossing, self.position)
        perpendicular = vec2_perp(self.direction)
        lateral_distance = abs(
            lateral[0] * perpendicular[0] + lateral[1] * perpendicular[1]
        )
        return lateral_distance <= self.width * 0.5


@dataclass
class RacingLinePoint:
    """A point on the optimal racing line."""
    position: Vec2
    direction: Vec2
    target_speed: float
    curvature: float  # 1/radius, 0 for straight


@dataclass
class Track:
    """
    Complete track representation.

    Contains centerline, boundaries, checkpoints, racing line, and metadata.
    """
    # Generation parameters
    seed: int | str
    theme: str
    complexity: float
    road_width: float
    length: float

    # Geometry
    centerline: list[Vec2] = field(default_factory=list)  # Ordered points forming loop
    segments: list[TrackSegment] = field(default_factory=list)
    checkpoints: list[Checkpoint] = field(default_factory=list)
    racing_line: list[RacingLinePoint] = field(default_factory=list)

    # Boundaries (for collision/rendering)
    left_boundary: list[Vec2] = field(default_factory=list)
    right_boundary: list[Vec2] = field(default_factory=list)

    # Spawn positions
    start_positions: list[Vec2] = field(default_factory=list)
    start_angles: list[float] = field(default_factory=list)

    # Properties
    num_laps: int = 3
    total_length: float = 0.0

    # Validation
    is_valid: bool = False
    validation_errors: list[str] = field(default_factory=list)

    # Theme data
    theme_data: dict[str, Any] = field(default_factory=dict)

    def get_checkpoint(self, index: int) -> Checkpoint:
        """Get checkpoint by index (wraps around)."""
        return self.checkpoints[index % len(self.checkpoints)]

    def get_next_checkpoint(self, current_index: int) -> Checkpoint:
        """Get next checkpoint in sequence."""
        return self.checkpoints[(current_index + 1) % len(self.checkpoints)]

    def get_racing_line_point(self, progress: float) -> RacingLinePoint:
        """
        Get the racing-line point at lap progress ``progress``.

        ``progress`` is wrapped into ``[0, 1)`` so callers can pass cumulative
        checkpoint counts greater than one lap; negative values clamp to the
        start of the line.  Returns a zeroed placeholder when the track has
        no racing line.
        """
        if not self.racing_line:
            return RacingLinePoint(vec2(0, 0), vec2(1, 0), 0.0, 0.0)
        if not math.isfinite(progress):
            progress = 0.0
        progress = progress % 1.0 if progress >= 0 else 0.0

        idx = progress * (len(self.racing_line) - 1)
        i = int(idx)
        t = idx - i

        if i >= len(self.racing_line) - 1:
            return self.racing_line[-1]

        a = self.racing_line[i]
        b = self.racing_line[i + 1]

        return RacingLinePoint(
            position=vec2_add(a.position, vec2_mul(vec2_sub(b.position, a.position), t)),
            direction=vec2_normalize(vec2_add(a.direction, vec2_mul(vec2_sub(b.direction, a.direction), t))),
            target_speed=a.target_speed + (b.target_speed - a.target_speed) * t,
            curvature=a.curvature + (b.curvature - a.curvature) * t
        )

    def get_spawn_position(self, index: int) -> tuple[Vec2, float]:
        """Get spawn position and angle for grid position."""
        if index < len(self.start_positions):
            return self.start_positions[index], self.start_angles[index]
        # Fallback to start/finish line
        if self.checkpoints:
            cp = self.checkpoints[0]
            offset = (index - len(self.start_positions)) * 3.0
            perp = vec2_perp(cp.direction)
            pos = vec2_add(cp.position, vec2_mul(perp, offset))
            return pos, vec2_angle(cp.direction)
        return vec2(0, 0), 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize track to dictionary."""
        return {
            'seed': self.seed,
            'theme': self.theme,
            'complexity': self.complexity,
            'road_width': self.road_width,
            'length': self.length,
            'centerline': [(float(p[0]), float(p[1])) for p in self.centerline],
            'segments': [
                {
                    'start': (float(s.start[0]), float(s.start[1])),
                    'end': (float(s.end[0]), float(s.end[1])),
                    'width': s.width,
                    'type': s.segment_type,
                    'corner_radius': s.corner_radius,
                    'corner_direction': s.corner_direction
                }
                for s in self.segments
            ],
            'checkpoints': [
                {
                    'position': (float(c.position[0]), float(c.position[1])),
                    'direction': (float(c.direction[0]), float(c.direction[1])),
                    'width': c.width,
                    'index': c.index,
                    'is_start_finish': c.is_start_finish
                }
                for c in self.checkpoints
            ],
            'racing_line': [
                {
                    'position': (float(r.position[0]), float(r.position[1])),
                    'direction': (float(r.direction[0]), float(r.direction[1])),
                    'target_speed': r.target_speed,
                    'curvature': r.curvature
                }
                for r in self.racing_line
            ],
            'left_boundary': [(float(p[0]), float(p[1])) for p in self.left_boundary],
            'right_boundary': [(float(p[0]), float(p[1])) for p in self.right_boundary],
            'start_positions': [(float(p[0]), float(p[1])) for p in self.start_positions],
            'start_angles': [float(a) for a in self.start_angles],
            'num_laps': self.num_laps,
            'total_length': self.total_length,
            'is_valid': self.is_valid,
            'validation_errors': self.validation_errors,
            'theme_data': self.theme_data
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Track:
        """
        Deserialize a track from a dictionary produced by :meth:`to_dict`.

        Raises
        ------
        ValueError
            If required keys are missing or hold values of the wrong type.
        """
        if not isinstance(data, dict):
            raise ValueError(f"Track data must be a dict, got {type(data).__name__}.")
        required = ("seed", "theme", "complexity", "road_width", "length", "centerline")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"Track data missing required keys: {missing}.")
        try:
            track = cls(
                seed=data['seed'],
                theme=data['theme'],
                complexity=float(data['complexity']),
                road_width=float(data['road_width']),
                length=float(data['length']),
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid track metadata in data: {exc}") from exc

        try:
            track.centerline = [vec2(float(p[0]), float(p[1])) for p in data['centerline']]
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"Invalid centerline in track data: {exc}") from exc
        track.segments = [_segment_from_dict(s) for s in data.get('segments', [])]
        track.checkpoints = [
            Checkpoint(
                position=vec2(c['position'][0], c['position'][1]),
                direction=vec2(c['direction'][0], c['direction'][1]),
                width=c['width'],
                index=c['index'],
                is_start_finish=c['is_start_finish']
            )
            for c in data.get('checkpoints', [])
        ]
        track.racing_line = [
            RacingLinePoint(
                position=vec2(r['position'][0], r['position'][1]),
                direction=vec2(r['direction'][0], r['direction'][1]),
                target_speed=r['target_speed'],
                curvature=r['curvature']
            )
            for r in data.get('racing_line', [])
        ]
        track.left_boundary = [vec2(p[0], p[1]) for p in data.get('left_boundary', [])]
        track.right_boundary = [vec2(p[0], p[1]) for p in data.get('right_boundary', [])]
        track.start_positions = [vec2(p[0], p[1]) for p in data.get('start_positions', [])]
        track.start_angles = data.get('start_angles', [])
        track.num_laps = data.get('num_laps', 3)
        track.total_length = data.get('total_length', 0.0)
        track.is_valid = data.get('is_valid', False)
        track.validation_errors = data.get('validation_errors', [])
        track.theme_data = data.get('theme_data', {})

        return track

