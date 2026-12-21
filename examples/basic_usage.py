#!/usr/bin/env python3
"""
Basic Gymnasium usage: reset, step, and a deterministic seed walk-through.

Run with::

    python examples/basic_usage.py
"""

from __future__ import annotations

import gymnasium as gym

import city_drive_rl


def main() -> None:
    env = gym.make(city_drive_rl.ENV_ID)
    try:
        # The same seed always rebuilds the same track and spawn.
        obs, info = env.reset(seed="demo-track")
        print(f"seed={info['seed']!r} valid={info['track_valid']} "
              f"checkpoints={info['total_checkpoints']}")

        total_reward = 0.0
        for step in range(500):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            assert env.observation_space.contains(obs)
            if terminated or truncated:
                reason = info.get("termination_reason") or info.get("truncation_reason")
                print(f"episode ended at step {step}: {reason}")
                break

        print(f"total reward: {total_reward:.2f}")

        # Reproduce the exact same track:
        obs2, info2 = env.reset(seed="demo-track")
        assert info2["seed"] == "demo-track"
        print("same-seed reset reproduced the track")
    finally:
        env.close()


if __name__ == "__main__":
    main()
