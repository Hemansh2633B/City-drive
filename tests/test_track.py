"""Track generation, validation, themes and serialization."""

from __future__ import annotations

import numpy as np
import pytest

from city_drive_rl.core.math import point_line_distance
from city_drive_rl.track.generator import (
    SUPPORTED_THEMES,
    TrackGenerator,
    TrackGeneratorConfig,
)
from city_drive_rl.track.track import Track
from city_drive_rl.vehicles.presets import get_vehicle_preset, list_vehicle_presets


@pytest.fixture
def generator():
    return TrackGenerator(TrackGeneratorConfig())


def test_every_supported_theme_generates_a_valid_track(generator):
    for theme in SUPPORTED_THEMES:
        track = generator.generate(101, theme=theme, complexity=0.5)
        assert track.is_valid, (theme, track.validation_errors)
        assert track.theme == theme
        assert len(track.checkpoints) >= generator.config.min_checkpoints


def test_unknown_theme_raises(generator):
    with pytest.raises(ValueError, match="theme"):
        generator.generate(1, theme="lava")


@pytest.mark.parametrize("seed", [True, 3.5, [1, 2], {"a": 1}, 2.0])
def test_invalid_seed_types_raise(generator, seed):
    with pytest.raises((ValueError, TypeError), match="seed"):
        generator.generate(seed)


def test_non_finite_parameters_raise(generator):
    with pytest.raises(ValueError, match="finite"):
        generator.generate(1, complexity=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        generator.generate(1, road_width=float("inf"))


def test_same_seed_same_track_across_generators():
    t1 = TrackGenerator(TrackGeneratorConfig()).generate("same-map", theme="snow")
    t2 = TrackGenerator(TrackGeneratorConfig()).generate("same-map", theme="snow")
    assert t1.seed == t2.seed == "same-map"
    assert len(t1.centerline) == len(t2.centerline)
    assert np.allclose(np.asarray(t1.centerline), np.asarray(t2.centerline))
    assert len(t1.checkpoints) == len(t2.checkpoints)


def test_generator_config_validation():
    with pytest.raises(ValueError, match="max_validation_attempts"):
        TrackGenerator(TrackGeneratorConfig(max_validation_attempts=0))
    with pytest.raises(ValueError):
        TrackGenerator(TrackGeneratorConfig(min_road_width=-1.0))


def test_exhausted_validation_returns_invalid_track_instead_of_crashing(
    generator, monkeypatch
):
    monkeypatch.setattr(
        TrackGenerator, "_validate_track", lambda self, track: False, raising=True
    )
    track = generator.generate(7)
    assert not track.is_valid
    assert track.validation_errors


def test_serialization_roundtrip(generator):
    track = generator.generate(42, theme="neon")
    restored = Track.from_dict(track.to_dict())
    assert restored.seed == track.seed
    assert restored.theme == track.theme
    assert np.allclose(np.asarray(restored.centerline), np.asarray(track.centerline))
    assert len(restored.checkpoints) == len(track.checkpoints)
    for segment, original in zip(restored.segments, track.segments):
        assert np.allclose(segment.left_boundary, original.left_boundary)
        assert np.allclose(segment.right_boundary, original.right_boundary)


def test_from_dict_rejects_missing_keys_and_bad_types():
    with pytest.raises(ValueError, match="missing required keys"):
        Track.from_dict({"seed": 1})
    with pytest.raises(ValueError, match="dict"):
        Track.from_dict(["not", "a", "dict"])
    with pytest.raises(ValueError, match="Invalid track metadata"):
        Track.from_dict(
            {
                "seed": 1,
                "theme": "asphalt",
                "complexity": "not-a-number",
                "road_width": 10.0,
                "length": 500.0,
                "centerline": [[0.0, 0.0], [1.0, 0.0]],
            }
        )


def test_racing_line_progress_is_wrapped(generator):
    track = generator.generate(11)
    for progress in (-0.25, 0.0, 0.5, 0.999, 1.0, 1.25):
        point = track.get_racing_line_point(progress)
        assert np.isfinite(point.position).all()


def test_checkpoints_are_indexed_and_start_finish_first(generator):
    track = generator.generate(5)
    assert track.checkpoints[0].is_start_finish
    for index, checkpoint in enumerate(track.checkpoints):
        assert checkpoint.index == index


@pytest.mark.parametrize("seed", [3, 11, 42, "grid"])
def test_starting_grid_has_no_overlapping_cars(generator, seed):
    track = generator.generate(seed, road_width=8.0)
    longest = max(get_vehicle_preset(n).length for n in list_vehicle_presets())
    positions = track.start_positions
    for i, first in enumerate(positions):
        for second in positions[i + 1 :]:
            assert np.linalg.norm(first - second) > longest

    widest = max(get_vehicle_preset(n).width for n in list_vehicle_presets())
    for position, angle in zip(positions, track.start_angles):
        offset = min(
            point_line_distance(position, track.centerline[i], track.centerline[i + 1])
            for i in range(len(track.centerline) - 1)
        )
        assert offset <= track.road_width * 0.5 - widest * 0.5 + 0.1
        heading = np.array([np.cos(angle), np.sin(angle)])
        assert np.dot(heading, track.checkpoints[0].direction) > 0.5
