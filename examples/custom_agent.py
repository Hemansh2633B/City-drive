#!/usr/bin/env python3
"""
Define a custom agent and run it for one episode.

The agent interface is minimal: anything with an ``act(observation)``
method works.  This example uses the shipped checkpoint heuristic plus a
tiny "full throttle" policy for comparison.

Run with::

    python examples/custom_agent.py
"""

from __future__ import annotations

import numpy as np

from city_drive_rl import RacingEnv, TrainingConfig
from city_drive_rl.ai.heuristic import CheckpointHeuristicAgent
from city_drive_rl.core.config import load_config


class FullThrottleAgent:
    """Drives straight at full throttle — a deliberately naive baseline."""

    def __init__(self, action_space):
        self.action_space = action_space

    def act(self, observation: np.ndarray) -> np.ndarray:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)


def run_episode(env, agent, seed, max_steps=800):
    obs, info = env.reset(seed=seed)
    total_reward = 0.0
    for _ in range(max_steps):
        obs, reward, terminated, truncated, info = env.step(agent.act(obs))
        total_reward += reward
        if terminated or truncated:
            break
    return {
        "reward": total_reward,
        "steps": info["step"],
        "laps": info["laps_completed"],
        "checkpoints": info["checkpoints_crossed"],
    }


def main() -> None:
    config = TrainingConfig()
    config.curriculum["enabled"] = False
    env = RacingEnv(config=config, game_config=load_config())
    try:
        heuristic = CheckpointHeuristicAgent(env.action_space, config.observation_mode)
        naive = FullThrottleAgent(env.action_space)

        print("heuristic:", run_episode(env, heuristic, seed="agent-demo"))
        print("full-throttle:", run_episode(env, naive, seed="agent-demo"))
    finally:
        env.close()


if __name__ == "__main__":
    main()
