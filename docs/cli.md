# Command line

Four console scripts are installed with the package, plus a dispatcher:

| Command | Purpose | Extra |
| --- | --- | --- |
| `city-drive` | dispatcher: `train`, `eval`, `view`, `game`, `test` | — |
| `city-drive-train` | PPO training (or `--agent random` smoke baseline) | `rl` for PPO |
| `city-drive-eval` | evaluate `random` / `heuristic` / a `model.zip` | `rl` for models |
| `city-drive-view` | watch an agent drive in a pygame window | `render` |
| `city-drive-game` | keyboard-driven training environment | `render` |

Every command also accepts `--help`.  Run without a subcommand,
`city-drive` starts `train`.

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
`--tensorboard`, `--output DIR`, `--dynamics {v2,legacy}`.

`--dynamics legacy` trains under the 0.1.0 physics, observations and
rewards (see [Environment](environment.md#behaviour-versions)).  Each run
records its setting in `run_config.json`, and `--resume` warns if the
checkpoint was trained with the other one.

Outputs: `model.zip` (Stable-Baselines3 native checkpoint) plus a JSON
metadata sidecar in `--output`.

## `city-drive-eval`

```bash
city-drive-eval --agent heuristic --num-seeds 5
city-drive-eval --agent training_runs/my-run/model.zip --seeds 1 2 3
```

Flags: `--agent {random,heuristic,<model.zip path>}`, `--seeds ...`,
`--num-seeds`, `--episodes-per-seed`, `--max-steps`, `--obs-mode`,
`--action-mode`, `--theme`, `--vehicle`, `--dynamics {v2,legacy}`,
`--output DIR`.  Use `--dynamics legacy` for models trained on 0.1.0.

Writes `evaluation.json` (summary + per-episode results) and
`evaluation.csv` to `--output`.  The summary reports track completion,
lap counts, collisions, lap times and the time to the finish of completed
runs; each episode also records its `finish_time` and why it ended.  There are deliberately **no** win rates or
race positions, which a single-agent evaluation cannot measure.  A
requested model that fails to load raises an error; it never silently
falls back to a random policy.

## `city-drive-view`

```bash
city-drive-view --seed 12345 --agent heuristic --max-steps 2000
city-drive-view --agent random --theme snow
```

Flags: `--seed`, `--agent {heuristic,random}`, `--max-steps` (`0` = run
until the window closes), `--theme`, `--obs-mode`, `--dynamics`,
`--config`.

Requires the `render` extra.  The heuristic needs vector or combined
observations.

## `city-drive game`

The interactive shell: pick a seed and drive the training environment
with the keyboard (arrows or WASD; Esc pauses, `+`/`-` zoom), with
settings that toggle renderer options and telemetry recording.  The race modes are available from Python
(`city_drive_rl.modes.race_modes`), not from the menus.  Requires the
`render` extra.

## `city-drive test`

Runs `pytest` against the repository's test suite (requires the `dev`
extra and a source checkout).
