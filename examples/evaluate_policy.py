#!/usr/bin/env python3
"""
Evaluate the shipped baseline agents on benchmark seeds.

Run with::

    python examples/evaluate_policy.py

Equivalent CLI::

    city-drive-eval --agent heuristic --num-seeds 5
"""

from __future__ import annotations

from city_drive_rl.ai.training_env import TrainingConfig, make_racing_env
from city_drive_rl.cli.evaluate import create_agent, evaluate_agent
from city_drive_rl.core.config import load_config


def main() -> None:
    game_config = load_config()
    config = TrainingConfig()
    config.curriculum["enabled"] = False
    config.max_episode_steps = 1_000

    env = make_racing_env(config, game_config)
    try:
        agent = create_agent("heuristic", env)
    finally:
        env.close()

    summary = evaluate_agent(
        agent,
        seeds=["benchmark-1", "benchmark-2", "benchmark-3"],
        config=config,
        game_config=game_config,
        max_steps=1_000,
        episodes_per_seed=1,
    )

    print(f"episodes:        {summary['num_episodes']}")
    print(f"mean reward:     {summary['mean_reward']:.2f}")
    print(f"completion rate: {summary['completion_rate']:.1%}")
    print(f"mean laps:       {summary['mean_laps']:.2f}")
    print(f"best lap time:   {summary['best_lap_time']}")


if __name__ == "__main__":
    main()
