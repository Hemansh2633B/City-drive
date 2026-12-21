#!/usr/bin/env python3
"""
Train a PPO policy with Stable-Baselines3 and keep the checkpoint.

Requires the ``rl`` extra::

    python -m pip install 'city-drive-rl[rl]'
    python examples/train_ppo.py

The run writes ``model.zip`` plus a JSON metadata sidecar into
``training_runs/example/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from city_drive_rl import TrainingConfig, make_racing_env


def main() -> int:
    try:
        from stable_baselines3 import PPO
    except ImportError:
        print(
            "This example needs Stable-Baselines3. Install it with:\n"
            "  python -m pip install 'city-drive-rl[rl]'",
            file=sys.stderr,
        )
        return 1

    output_dir = Path("training_runs/example")
    output_dir.mkdir(parents=True, exist_ok=True)

    config = TrainingConfig()
    config.curriculum["enabled"] = False
    config.max_episode_steps = 1000

    env = make_racing_env(config)
    try:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=3e-4,
            n_steps=512,
            batch_size=64,
            seed=42,
        )
        # Keep the example short; raise timesteps for a real run.
        model.learn(total_timesteps=2_000)

        checkpoint = output_dir / "model.zip"
        model.save(str(checkpoint))
        metadata = {
            "seed": 42,
            "timesteps": 2_000,
            "observation_mode": config.observation_mode.value,
            "action_mode": config.action_mode.value,
            "checkpoint": checkpoint.name,
        }
        (output_dir / "model_meta.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        print(f"saved checkpoint: {checkpoint}")
        print(f"evaluate it with: city-drive-eval --agent {checkpoint}")
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
