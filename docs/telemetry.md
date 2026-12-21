# Telemetry & Replays

## Recording

```python
from city_drive_rl.telemetry.telemetry import TelemetryRecorder

recorder = TelemetryRecorder(
    {
        "enabled": True,
        "log_frequency": 1,          # record every Nth step
        "export_format": "both",     # "json" | "csv" | "both"
        "include_actions": True,
        "include_rewards": True,
        "include_observations": False,
    },
    output_dir="logs",               # relative replay_dir resolves here
)

recorder.start_recording(
    seed="my-run",
    mode="training",
    track_config={"num_laps": 3},
    vehicle_config={"preset": "balanced"},
    physics_config={},
    ai_config={},
    training_config={},
    participants=[{"name": "player"}],
)
recorder.record_frame({"time": 0.016, "position": [1.0, 2.0], ...})
path = recorder.finish_recording({"completed": False})
```

Notes:

- Constructing a recorder **touches no filesystem**; directories are
  created lazily on first save.
- A disabled recorder is a no-op (`finish_recording` returns `None`).
- `export_format` is validated at construction; anything other than
  `json`/`csv`/`both` raises `ValueError`.
- Relative `replay_dir` values resolve inside `output_dir`, so tests and
  tools can redirect all artefacts with one argument.

## Export formats

- **JSON** — the full `ReplayData` document: format version, timestamp,
  seed, mode, configuration snapshots, participant names, frames and
  results.  This is what `ReplayPlayer.load` reads.
- **CSV** — one row per frame with the numeric telemetry columns
  (position, speeds, inputs, lap/checkpoint counters, optional rewards
  and actions); convenient for spreadsheets and pandas.

## Playback

```python
from city_drive_rl.telemetry.telemetry import ReplayPlayer

player = ReplayPlayer.load("logs/replays/replay_training_my-run_....json")
frame = player.get_frame(0)
player.step()          # advance one frame
player.seek(100)       # jump to frame 100
player.seek_time(2.5)  # jump to first frame at t >= 2.5 s
```

Loading validates the document strictly:

| Problem | Error |
| --- | --- |
| file missing | `FileNotFoundError` |
| non-`.json` suffix | `ValueError` |
| invalid JSON / not an object | `ValueError` |
| incompatible format major version | `ValueError` |
| frame not an object / unknown fields / missing fields / bad types | `ValueError` with the frame index |

See [Security](security.md) for the trust model.

## The interactive shell

`city-drive game` records telemetry for races and training sessions
using the `telemetry` section of the configuration (`export_format`,
`include_*` flags, `replay_dir`).  Playback from the shell uses the same
`ReplayPlayer`.
