# Configuration

## Layers

1. **Packaged default** — `city_drive_rl/configs/default.yaml`, loaded
   automatically by `city_drive_rl.load_config()` with no arguments.  It
   is read through `importlib.resources`, so it works from any working
   directory in an installed distribution.
2. **Override files** — YAML fragments merged on top of the base by
   `load_config_with_overrides(base_path, [path1, path2, ...])`; later
   files win.  Fragments may be partial; the merged result is validated.
3. **Environment-level settings** — `TrainingConfig` (observation/action
   modes, rewards, termination, curriculum, sensor config) is a typed
   dataclass validated on construction.

## Sections of `default.yaml`

| Section | Key settings |
| --- | --- |
| `game` | `fixed_dt` (timestep, default 1/60 s), `physics_substeps` |
| `track` | `min_road_width`, default `theme` |
| `training.curriculum` | `enabled`, ordered `stages` with `name`, `complexity`, `road_width_multiplier`, `speed_multiplier` |
| `telemetry` | `enabled`, `log_frequency`, `export_format` (`json`/`csv`/`both`), `save_replays`, `replay_dir`, `log_dir`, `include_*` flags |
| `render` | window size, camera smoothing/zoom, `show_minimap`, `show_racing_line`, `show_checkpoints`, `show_hitboxes`, `show_debug_overlay`, colour table |
| `race` | `catchup_enabled` rubber-banding for interactive races |

Vehicle presets and AI profiles are **code** (typed dataclasses in
`vehicles/presets.py` and `ai/npc_ai.py`), not YAML, so they validate
strictly.

## Loading and overriding

```python
from city_drive_rl.core.config import load_config, load_config_with_overrides

config = load_config()                       # packaged default
config = load_config("/path/to/site.yaml")   # full file (validated)

merged = load_config_with_overrides(
    None, ["experiments/snow.yaml", "experiments/hard.yaml"]
)
print(merged.track.theme)
```

A file used as a *full* configuration must contain the essential keys
(`game.fixed_dt`, `game.physics_substeps`, `track.min_road_width`) with
sane values; missing keys raise `ConfigError`.  Override fragments may
omit them.

## Validation

- `Config.require("a.b.c")` raises `ConfigError` for missing dotted keys.
- `TrainingConfig.validate()` rejects unknown reward/termination keys,
  invalid sensor settings, unknown themes and inconsistent curriculum
  stages — with messages listing the allowed values.
- All YAML is parsed with `yaml.safe_load` (see [Security](security.md)).

## Per-episode overrides

```python
env.reset(options={"theme": "neon", "complexity": 0.8, "road_width": 12.0})
```

These affect only the next episode; they do not mutate the configuration
object.
