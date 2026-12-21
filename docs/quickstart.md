# Quickstart

## In Python (Gymnasium)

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

## With a real baseline policy

The shipped `CheckpointHeuristicAgent` needs no training and actually
drives toward the next checkpoint:

```python
from city_drive_rl.ai.heuristic import CheckpointHeuristicAgent

agent = CheckpointHeuristicAgent(env.action_space)
obs, info = env.reset(seed="demo")
obs, reward, terminated, truncated, info = env.step(agent.act(obs))
```

## From the shell

```bash
city-drive-view --seed 12345 --agent heuristic --max-steps 2000   # needs [render]
city-drive-eval --agent heuristic --num-seeds 5
city-drive-train --agent ppo --seed 42 --timesteps 200000         # needs [rl]
city-drive game                                                   # interactive shell, needs [render]
```

See the [command-line reference](cli.md) for every flag.

## Training with Stable-Baselines3

```bash
python -m pip install 'city-drive-rl[rl]'
city-drive-train --agent ppo --seed 42 --timesteps 200000 \
    --output training_runs/my-run
city-drive-eval --agent training_runs/my-run/model.zip --num-seeds 10
```

Checkpoints are Stable-Baselines3 `model.zip` files plus a JSON metadata
sidecar; a missing or incompatible checkpoint fails loudly instead of
falling back to a random policy.

## Runnable examples

The `examples/` directory contains complete scripts:

| Script | Demonstrates |
| --- | --- |
| `examples/basic_usage.py` | reset/step loop, seed reproduction |
| `examples/custom_agent.py` | writing your own agent class |
| `examples/train_ppo.py` | PPO training and checkpointing (`rl` extra) |
| `examples/evaluate_policy.py` | benchmark evaluation summaries |
| `examples/replay_recording.py` | telemetry recording and replay playback |
| `examples/custom_config.py` | overrides, sensor/discrete environment |
