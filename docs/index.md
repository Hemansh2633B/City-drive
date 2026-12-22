# City Drive RL

A seeded 2D top-down racing simulator and Gymnasium environment for
reproducible driving and reinforcement-learning work.

## What you get

- **Gymnasium environment** registered as `CityDrive-v0` with documented
  observation modes (`vector`, `sensor`, `combined`), action modes
  (`continuous`, `discrete`), rewards, termination and truncation rules.
- **Deterministic procedural tracks** with validation, themes and
  reproducible string or integer seeds.
- **Configurable vehicle physics** — grip per surface, drift, downforce,
  boost — and five built-in vehicle presets.
- **Race modes and scripted NPC AI** (Python API): time trials on a shared
  track without contact, or wheel-to-wheel racing.
- **Telemetry and replay** in plain JSON/CSV with an explicit format
  version.
- **Training and evaluation CLIs** built on Stable-Baselines3 (optional).

## Documentation map

| Page | Contents |
| --- | --- |
| [Installation](installation.md) | install from source, extras, building distributions |
| [Quickstart](quickstart.md) | first steps in Gymnasium and with the CLIs |
| [Environment](environment.md) | observation/action modes, rewards, termination, `info` keys |
| [Configuration](configuration.md) | `default.yaml` sections and override files |
| [Determinism](determinism.md) | exact guarantees and their limits |
| [Security](security.md) | YAML parsing, replay trust boundaries, reporting |
| [Telemetry & Replays](telemetry.md) | recording, export, playback |
| [Command line](cli.md) | `city-drive*` entry points |
| [Performance](performance.md) | throughput measurements and how to repeat them |
| [API reference](api/package.md) | every public callable, generated from docstrings |

## Design notes

- The distribution installs as `city-drive-rl`; the import package is
  `city_drive_rl` — a single canonical namespace with no generic top-level
  modules.
- Core dependencies are only NumPy, Gymnasium and PyYAML; pygame
  (`render` extra), Stable-Baselines3 (`rl` extra), TensorBoard
  (`tensorboard` extra) and developer tools (`dev` extra) are optional.
- Nothing in the core imports pygame or Stable-Baselines3.
