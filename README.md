# City Drive RL

A seeded 2D top-down racing simulator and Gymnasium environment for
reproducible driving and reinforcement-learning work.  Every track, spawn
and random draw comes from an explicit seed, so an experiment you run today
can be reproduced exactly tomorrow — on the same machine, configuration and
seed.

The distribution installs as **`city-drive-rl`** and imports as
**`city_drive_rl`**.  It provides:

- a Gymnasium environment registered as **`CityDrive-v0`**
  (observation modes `vector`, `sensor`, `combined`; action modes
  `continuous`, `discrete`),
- deterministic procedural track generation with validation and themes,
- configurable vehicle physics (drift, downforce, grip by surface),
- scripted NPC AI profiles and race modes (one-vs-one, one-vs-four,
  AI-vs-AI; used from Python), run as time trials by default: one track,
  no contact between cars, ranked by time to the finish,
- telemetry recording, CSV/JSON export and replay playback,
- PPO training and evaluation CLIs (Stable-Baselines3, optional extra),
- an interactive driving shell and a live training viewer (Pygame, optional
  extra).

## Installation

The project uses a `src/` layout and installs from a source checkout with
standard pip:

```bash
git clone https://github.com/Hemansh2633B/City-drive.git
cd City-drive
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .       # core: numpy, gymnasium, pyyaml
```

Optional features are grouped into extras:

```bash
python -m pip install -e '.[rl]'         # Stable-Baselines3 for PPO training
python -m pip install -e '.[render]'     # pygame-ce for windows/viewer/shell
python -m pip install -e '.[tensorboard]'# TensorBoard logging
python -m pip install -e '.[dev]'        # pytest, coverage, ruff, build, twine
python -m pip install -e '.[full]'       # everything above
```

To build distributable artifacts locally (no publishing is performed):

```bash
python -m pip install build
python -m build
python -m twine check dist/*
```

## Quickstart

```python
import numpy as np
import gymnasium as gym
import city_drive_rl

env = gym.make(city_drive_rl.ENV_ID)          # "CityDrive-v0"
obs, info = env.reset(seed=42)                # int or str seed

for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset(seed="episode-2")

env.close()
```

A dependency-free baseline that actually drives toward the checkpoints:

```python
from city_drive_rl.ai.heuristic import CheckpointHeuristicAgent

agent = CheckpointHeuristicAgent(env.action_space)
obs, info = env.reset(seed="demo")
obs, _, terminated, truncated, info = env.step(agent.act(obs))
```

## Environment reference

### Observation modes (`TrainingConfig.observation_mode`)

| Mode | Shape | Contents |
| --- | --- | --- |
| `vector` (default) | `(80,)` | fixed driving state — see `city_drive_rl.vector_observation_layout()` for the exact feature list |
| `sensor` | `(num_rays + 6,)` | normalised distances to the road edges + 6 vehicle-state values |
| `combined` | `(80 + num_rays + 6,)` | `vector` followed by `sensor` |
| `image` | — | **not implemented**: the environment raises `ValueError` instead of returning placeholder pixels |

All emitted observations are finite and contained in the declared
`observation_space`.

### Action modes (`TrainingConfig.action_mode`)

- `continuous` (default): `Box([-1, 0, 0], [1, 1, 1])` —
  steering, throttle, brake.
- `discrete`: `Discrete(5)` — left, right, accelerate, brake, coast.

### Rewards

Reward coefficients live in `TrainingConfig.rewards` (defaults defined
alongside the dataclass): progress along the track (paid only on the
road), a speed bonus above 5 m/s, checkpoint and lap bonuses, and
penalties for collisions, off-road time, driving backwards or the wrong
way, drifting (`spin_penalty`) and idling.  `step()` returns the reward
for that step; `info["reward"]` is the accumulated episode total.

### Termination and truncation

- **Termination** (`terminated=True`): finished `num_laps` laps, left
  the track for too long (`max_offroad_time`), too many collisions
  (`max_collisions`), idling too long (`max_idle_time`), or driving the
  wrong way too long (`max_wrong_way_time`).
- **Truncation** (`truncated=True`): `max_episode_steps` or
  `max_race_time` reached.

Termination is checked before truncation, so a natural end wins when both
fire on the same step.

`info` always includes `seed`, `reward`, `step`, `laps_completed`,
`checkpoint`, `checkpoints_crossed`, `race_time`, `terminated`,
`truncated`, `track_valid`, `track_errors`, `action_mode`,
`observation_mode` and, when applicable, `termination_reason` /
`truncation_reason`.

### Seeding and options

```python
env.reset(seed=1234)                 # integer seed
env.reset(seed="experiment-a")       # readable string seed (hashed for Gymnasium)
env.reset(options={"seed": 1234})    # per-episode override without re-seeding the RNG
env.reset(options={"theme": "snow", "complexity": 0.7, "road_width": 14.0})
```

The original seed appears in `info["seed"]` and fully determines the track
geometry, spawn grid and per-step surface samples.

## Determinism

Given the same seed, configuration and dependency versions:

- track generation, spawn pose and collision ordering are reproducible;
- string seeds are hashed with a stable algorithm (not Python's salted
  `hash()`), so they are reproducible across processes;
- a seeded `reset()` followed by unseeded `reset()` calls continues a
  reproducible seed sequence from Gymnasium's per-environment RNG.

See `docs/determinism.md` for the precise guarantees and their limits
(bit-for-bit reproducibility is claimed only within a fixed environment).

## Command-line tools

Installed entry points (equivalent subcommands exist on `city-drive`):

| Command | Purpose |
| --- | --- |
| `city-drive-train` | PPO training (requires `rl` extra) or `--agent random` baseline |
| `city-drive-eval` | evaluate `random` / `heuristic` / SB3 policies on benchmark seeds |
| `city-drive-view` | watch an agent drive in a pygame window (`render` extra) |
| `city-drive-game` | keyboard-driven shell for the training environment, with settings and telemetry recording (`render` extra) |
| `city-drive` | dispatcher: `city-drive {train,eval,view,game,test}` (`train` without a command) |

Examples:

```bash
city-drive-train --agent ppo --seed 42 --timesteps 200000
city-drive-eval --agent heuristic --num-seeds 5
city-drive-view --seed 12345 --agent heuristic --max-steps 2000
city-drive game
city-drive-eval --agent old/model.zip --dynamics legacy   # a 0.1.0 model
```

## Upgrading from 0.1.0

The default physics, observations and rewards changed.
`TrainingConfig.legacy()`, or `--dynamics legacy` on the command line,
reproduces 0.1.0; see [CHANGELOG.md](CHANGELOG.md).

Training checkpoints are written as `model.zip` (Stable-Baselines3 native)
plus a JSON metadata sidecar; evaluation reports per-episode rewards and
progress.

## Telemetry and replay

The interactive shell records telemetry (configurable via the `telemetry`
section of the configuration), exports CSV/JSON, and can replay saved
runs.  Replays are plain JSON with an explicit format version
(`city_drive_rl.telemetry.REPLAY_FORMAT_VERSION`).  Note that replay files
are trusted input from your own runs — see `docs/security.md` before
loading replay data you did not record yourself.

## Testing

```bash
python -m pip install -e '.[dev]'
pytest                          # full suite
pytest --cov=city_drive_rl      # with coverage
ruff check src tests examples scripts   # lint
```

The suite covers determinism, physics/track/vehicle invariants, Gymnasium
API compliance (including the explicit image-mode rejection), race and
training helpers, telemetry round-trips, CLI smoke tests and packaging
smoke tests.

## Documentation

Documentation is built with MkDocs (single system, no other doc tooling):

```bash
python -m pip install mkdocs mkdocs-material "mkdocstrings[python]"
mkdocs serve
```

Sources live in `docs/` — guides for installation, configuration,
determinism, security, plus a complete API reference for every public
callable.

## Repository layout

```
src/city_drive_rl/     package (core, track, vehicles, ai, modes,
                       telemetry, ui, cli, configs, game)
tests/                 pytest suite
examples/              runnable scripts
docs/                  MkDocs documentation source
.github/workflows/     CI and release workflows
```

## License

MIT — see [LICENSE](LICENSE).
