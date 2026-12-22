# Environment reference

`city_drive_rl.RacingEnv` is a standard Gymnasium environment; the
registered id is `city_drive_rl.ENV_ID` (`"CityDrive-v0"`).

```python
import gymnasium as gym
import city_drive_rl

env = gym.make(city_drive_rl.ENV_ID)
```

## Observation modes

Set via `TrainingConfig.observation_mode` (string or
`city_drive_rl.ObservationMode`):

| Mode | Shape | Contents |
| --- | --- | --- |
| `vector` (default) | `(80,)` | fixed driving state; see `city_drive_rl.vector_observation_layout()` for the exact feature list |
| `sensor` | `(num_rays + 6,)` | normalised ray distances to the road edges or an obstacle (`[0, 1]`, `1.0` = nothing within range) plus 6 vehicle-state values |
| `combined` | `(80 + num_rays + 6,)` | the vector block followed by the sensor block |
| `image` | — | **not implemented** — `RacingEnv` raises `ValueError` rather than returning placeholder pixels |

All emitted observations are finite and contained in the declared
`observation_space` (padding slots are exactly zero).

Sensor settings live in `TrainingConfig.sensor_config`:
`num_rays` (int ≥ 1), `max_distance` (metres > 0) and optional `angles`
(list of radian offsets, length `num_rays`; `None` = evenly spaced).

## Behaviour versions

Three `TrainingConfig` fields select the simulation rules.  The default,
`"v2"`, fixes the problems of 0.1.0; `"legacy"` reproduces 0.1.0 exactly,
so older results and models can be used.

| Field | `"v2"` (default) | `"legacy"` |
| --- | --- | --- |
| `dynamics` | two-axle tyre model | 0.1.0 force model |
| `observation_version` | rays measure the road edges; racing-line features look ahead | rays always read `1.0`; racing-line features jump between checkpoints |
| `reward_version` | progress along the track, on the road only | distance travelled |

```python
from city_drive_rl import RacingEnv, TrainingConfig

env = RacingEnv(TrainingConfig.legacy())            # all three as in 0.1.0
env = RacingEnv(TrainingConfig(dynamics="legacy"))  # just the physics
```

On the command line, `--dynamics legacy` selects all three.  Rewards from
the two versions are not comparable.  See the
[changelog](https://github.com/Hemansh2633B/City-drive/blob/main/CHANGELOG.md)
for every change.

`TrainingConfig.vehicle_preset` picks the car (`balanced` by default).

## Action modes

Set via `TrainingConfig.action_mode`:

- `continuous` (default): `Box([-1, 0, 0], [1, 1, 1])` —
  steering, throttle, brake. Out-of-range values are clipped; non-finite
  values raise `ValueError`.
- `discrete`: `Discrete(5)` — `0` left, `1` right, `2` accelerate,
  `3` brake, `4` coast. Integers outside `[0, 4]` raise `ValueError`.

## Rewards

Coefficients are configured in `TrainingConfig.rewards` (defaults in
`default_rewards()`). Components with the default `reward_version="v2"`:

| Key | Meaning |
| --- | --- |
| `progress_per_meter` | × metres gained along the track; gains count only on the road, losses always |
| `speed_bonus_factor` | × forward speed × seconds, above 5 m/s, on the road and gaining ground |
| `checkpoint_bonus` | per forward gate crossing |
| `lap_bonus` | when the start/finish gate closes a lap |
| `collision_penalty` | × contacts recorded during the step |
| `offroad_penalty_per_second` | × seconds spent off-road |
| `backward_penalty` | × seconds spent driving backwards |
| `spin_penalty` | × seconds spent drifting |
| `idle_penalty` | × seconds idling (below minimum speed for over a second) |
| `wrong_way_penalty` | × seconds moving against the track (after a second) |

With `reward_version="legacy"`, progress is the distance travelled while
moving forward (`backward_penalty` × distance otherwise), the speed bonus
is paid every step, and "wrong way" means heading away from the next
checkpoint.

The step reward is returned directly by `step()`;
`info["reward"]` is the accumulated episode total.

## Termination and truncation

**Termination** (`terminated=True`, natural episode end):

| Condition | Threshold key |
| --- | --- |
| all laps completed | `num_laps` |
| off-road too long | `termination.max_offroad_time` |
| too many collisions | `termination.max_collisions` |
| idling too long | `termination.max_idle_time` |
| driving wrong way too long | `termination.max_wrong_way_time` |

**Truncation** (`truncated=True`, budget exhausted):

| Condition | Key |
| --- | --- |
| step budget | `max_episode_steps` |
| simulated time budget | `max_race_time` |

Termination conditions are evaluated before truncation, so a natural end
wins when both fire on the same step.  The reason is reported as
`info["termination_reason"]` or `info["truncation_reason"]`.

## `info` dictionary

Always present: `step`, `time`, `race_time`, `seed`, `reward`,
`position`, `angle`, `speed`, `lap`/`laps_completed`, `checkpoint`,
`checkpoints_crossed`, `lap_times`, `current_lap_time`, `best_lap_time`,
`collision_count`, `offroad_time`, `track_valid`, `track_errors`,
`track_length`, `total_checkpoints`, `next_checkpoint`, `terminated`,
`truncated`, `action_mode`, `observation_mode`, `dynamics`, `on_road`,
`is_drifting`, `total_offroad_time`.  On episode end: `termination_reason` or
`truncation_reason`.

## Seeding and reset options

```python
env.reset(seed=1234)                 # integer seed
env.reset(seed="experiment-a")       # readable string seed
env.reset(options={"seed": 1234})    # per-episode override
env.reset(options={"theme": "snow", "complexity": 0.7, "road_width": 14.0})
```

- `seed` accepts `int`, `str` or `None`.  String seeds are hashed with a
  stable algorithm (not Python's salted `hash()`).
- Without a seed, a new one is drawn from Gymnasium's per-environment RNG
  — a seeded `reset()` followed by unseeded `reset()` calls stays
  reproducible within a process (see [Determinism](determinism.md)).
- Unknown `options` keys raise `ValueError`; `info["seed"]` always
  reports the seed actually used.

## Rendering

- `render_mode="human"` opens a pygame window (requires the `render`
  extra; otherwise a `RuntimeError` explains what to install).
- `render_mode="rgb_array"` returns the same view as an `H x W x 3`
  `uint8` array.
- `render_mode=None` (default) returns `None` from `render()`.
- Closing the window sets `render_mode` back to `None` until the next
  `reset()`.

## Registration

Importing `city_drive_rl` registers `CityDrive-v0` exactly once per
process (repeat imports are safe):

```python
import city_drive_rl
env = gym.make(city_drive_rl.ENV_ID)
```
