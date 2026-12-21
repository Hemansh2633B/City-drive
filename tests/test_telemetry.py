"""Telemetry recording, export formats and replay loading/validation."""

from __future__ import annotations

import csv
import json

import pytest

from city_drive_rl.telemetry.telemetry import (
    REPLAY_FORMAT_VERSION,
    ReplayPlayer,
    TelemetryRecorder,
)


def _recorder(tmp_path, **overrides):
    config = {
        "enabled": True,
        "log_frequency": 1,
        "export_format": "both",
        "save_replays": True,
        "include_observations": False,
        "include_actions": True,
        "include_rewards": True,
        "compression": False,
    }
    config.update(overrides)
    return TelemetryRecorder(config, output_dir=str(tmp_path / "logs"))


def _record_session(recorder, frames=3):
    recorder.start_recording(
        seed=42,
        mode="test",
        track_config={"num_laps": 3},
        vehicle_config={"preset": "balanced"},
        physics_config={},
        ai_config={},
        training_config={},
        participants=[{"name": "Car 1"}],
    )
    for i in range(frames):
        recorder.record_frame({"time": i * 0.016, "position": [float(i), 0.0]})
    return recorder.finish_recording({"completed": False})


def test_recorder_init_touches_no_filesystem(tmp_path):
    recorder = _recorder(tmp_path)
    assert not (tmp_path / "logs").exists()
    assert not (tmp_path / "replays").exists()
    assert recorder.enabled


def test_disabled_recorder_is_a_noop(tmp_path):
    recorder = _recorder(tmp_path, enabled=False)
    recorder.start_recording(
        seed=1, mode="x", track_config={}, vehicle_config={}, physics_config={},
        ai_config={}, training_config={}, participants=[],
    )
    recorder.record_frame({})
    assert recorder.finish_recording({}) is None
    assert not (tmp_path / "logs").exists()


def test_invalid_export_format_rejected(tmp_path):
    with pytest.raises(ValueError, match="export_format"):
        _recorder(tmp_path, export_format="xml")


def test_recording_roundtrip_json_and_csv(tmp_path):
    recorder = _recorder(tmp_path)
    saved = _record_session(recorder, frames=3)
    assert saved and saved.endswith(".json")

    # CSV was written next to the JSON, under output_dir/replays.
    csv_files = list((tmp_path / "logs" / "replays").glob("*.csv"))
    assert csv_files, "CSV export missing"
    with csv_files[0].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0][0] == "step"
    assert len(rows) == 4  # header + 3 frames

    player = ReplayPlayer.load(saved)
    assert len(player.replay_data.frames) == 3
    assert player.replay_data.version == REPLAY_FORMAT_VERSION
    assert player.replay_data.seed == 42

    frame = player.get_frame(0)
    assert frame.position == [0.0, 0.0]
    assert player.step() is not None
    assert player.seek(2) is not None
    assert player.get_frame(99) is None


def test_replay_version_is_written_and_readable(tmp_path):
    recorder = _recorder(tmp_path, export_format="json")
    saved = _record_session(recorder, frames=1)
    with open(saved, encoding="utf-8") as handle:
        data = json.load(handle)
    assert data["version"] == REPLAY_FORMAT_VERSION


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ReplayPlayer.load(str(tmp_path / "nope.json"))


def test_load_rejects_non_json_and_invalid_json(tmp_path):
    txt = tmp_path / "run.txt"
    txt.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported replay format"):
        ReplayPlayer.load(str(txt))

    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        ReplayPlayer.load(str(bad))

    not_object = tmp_path / "list.json"
    not_object.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        ReplayPlayer.load(str(not_object))


def test_load_rejects_malformed_frames(tmp_path):
    recorder = _recorder(tmp_path, export_format="json")
    saved = _record_session(recorder, frames=1)

    base = json.load(open(saved, encoding="utf-8"))

    # Unknown field
    data = json.loads(json.dumps(base))
    data["frames"][0]["bogus_field"] = 1
    path = tmp_path / "unknown.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown fields"):
        ReplayPlayer.load(str(path))

    # Missing field
    data = json.loads(json.dumps(base))
    del data["frames"][0]["speed"]
    path = tmp_path / "missing.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="missing fields"):
        ReplayPlayer.load(str(path))

    # Non-dict frame
    data = json.loads(json.dumps(base))
    data["frames"][0] = "corrupt"
    path = tmp_path / "corrupt.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="frame 0"):
        ReplayPlayer.load(str(path))


def test_log_frequency_downsamples_frames(tmp_path):
    recorder = _recorder(tmp_path, export_format="json", log_frequency=2)
    recorder.start_recording(
        seed=7, mode="test", track_config={}, vehicle_config={}, physics_config={},
        ai_config={}, training_config={}, participants=[],
    )
    for i in range(5):
        recorder.record_frame({"time": float(i)})
    saved = recorder.finish_recording({})
    player = ReplayPlayer.load(saved)
    # steps 2 and 4 are logged (step 1..5, every 2nd)
    assert len(player.replay_data.frames) == 2
