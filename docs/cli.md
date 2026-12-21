# Command line

Four console scripts are installed with the package, plus a dispatcher:

| Command | Purpose | Extra |
| --- | --- | --- |
| `city-drive` | dispatcher: `train`, `eval`, `view`, `game`, `test` | — |
| `city-drive-train` | PPO training (or `--agent random` smoke baseline) | `rl` for PPO |
| `city-drive-eval` | evaluate `random` / `heuristic` / a `model.zip` | `rl` for models |
| `city-drive-view` | watch an agent drive in a pygame window | `render` |
| `city-drive-game` | interactive racing shell (menus, races, replays) | `render` |

Every command also accepts `--help`.

## `city-drive-train`

```bash
city-drive-train --agent ppo --seed 42 --timesteps 200000 \
    --output training_runs/my-run
city-drive-train --agent random --seed 1        # no-dependency smoke run
```

Important flags: `--agent {ppo,random}`, `--seed` (int or text),
`--timesteps`, `--max-steps` (episode budget), `--obs-mode`,
`--action-mode`, `--theme`, `--complexity`, `--road-width`,
`--no-curriculum`, `--resume MODEL.zip`, `--checkpoint-interval`,
`--learning-rate`, `--n-steps`, `--batch-size`, `--device`,
`--tensorboard`, `--output DIR`.

Outputs: `model.zip` (Stable-Baselines3 native checkpoint) plus a JSON
metadata sidecar in `--output`.

## `city-drive-eval`

```bash
city-drive-eval --agent heuristic --num-seeds 5
city-drive-eval --agent training_runs/my-run/model.zip --seeds 1 2 3
```

Flags: `--agent {random,heuristic,<model.zip path>}`, `--seeds ...`,
`--num-seeds`, `--episodes-per-seed`, `--max-steps`, `--obs-mode`,
`--action-mode`, `--theme`, `--output DIR`.

Writes `evaluation.json` (summary + per-episode results) and
`evaluation.csv` to `--output`.  The summary reports track completion,
lap counts, collisions and lap times — deliberately **no** win rates or
race positions, which a single-agent evaluation cannot measure.  A
requested model that fails to load raises an error; it never silently
falls back to a random policy.

## `city-drive-view`

```bash
city-drive-view --seed 12345 --agent heuristic --max-steps 2000
city-drive-view --agent random --theme snow
```

Flags: `--seed`, `--agent {heuristic,random}`, `--max-steps` (`0` = run
until the window closes), `--theme`, `--obs-mode`, `--config`.

Requires the `render` extra.  The heuristic needs vector or combined
observations.

## `city-drive game`

The interactive shell: main menu, training entry with seed entry,
settings that toggle live renderer options, pause/results menus, race
modes (one-vs-one, one-vs-four, AI training viewer), telemetry recording
and replay.  Requires the `render` extra.

## `city-drive test`

Runs `pytest` against the repository's test suite (requires the `dev`
extra and a source checkout).
