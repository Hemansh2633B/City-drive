"""
Record golden trajectories that pin the 0.1.0 simulation behaviour.

``tests/data/golden_v0_1_0.json`` was produced by running this script against
the ``city-drive-rl==0.1.0`` release.  The regression tests replay the stored
actions through ``TrainingConfig.legacy()`` and compare the results, so the
compatibility mode stays faithful to 0.1.0.

Regenerate only against a 0.1.0 installation::

    python -m venv /tmp/v010 && /tmp/v010/bin/pip install city-drive-rl==0.1.0
    /tmp/v010/bin/python scripts/record_golden_trajectories.py tests/data/golden_v0_1_0.json
"""

from __future__ import annotations

import json
import sys

import numpy as np

from city_drive_rl import RacingEnv, TrainingConfig
from city_drive_rl.ai.heuristic import CheckpointHeuristicAgent

SAMPLE_EVERY = 20
STEPS = 300


def make_config(**overrides) -> TrainingConfig:
    """Return a 0.1.0-compatible config on both old and new releases."""
    factory = getattr(TrainingConfig, "legacy", None)
    return factory(**overrides) if factory else TrainingConfig(**overrides)


def action_sequence(action_mode: str) -> list:
    """Fixed pseudo-random driving inputs, independent of the library RNG."""
    rng = np.random.default_rng(20261221)
    actions = []
    held = None
    for i in range(STEPS):
        if i % 15 == 0:
            steering = float(rng.uniform(-0.8, 0.8))
            throttle = float(rng.uniform(0.5, 1.0))
            brake = float(rng.uniform(0.0, 1.0)) if rng.random() < 0.1 else 0.0
            held = [steering, throttle, brake]
        if action_mode == "discrete":
            actions.append(int(rng.integers(0, 5)) if i % 3 == 0 else 2)
        else:
            actions.append(list(held))
    return actions


def record(
    name: str,
    seed,
    overrides: dict,
    steps: int = STEPS,
    sample_every: int = SAMPLE_EVERY,
    heuristic: bool = False,
) -> dict:
    env = RacingEnv(make_config(**overrides))
    obs, info = env.reset(seed=seed)
    action_mode = env.train_config.action_mode.value
    agent = CheckpointHeuristicAgent(env.action_space) if heuristic else None
    scripted = None if heuristic else action_sequence(action_mode)
    samples = [{"step": 0, "obs": obs.astype(float).tolist()}]
    actions = []
    for i in range(1, steps + 1):
        if agent is not None:
            action = [float(v) for v in np.asarray(agent.act(obs), np.float32)]
        else:
            action = scripted[i - 1]
        actions.append(action)
        action_value = action if action_mode == "discrete" else np.array(action, np.float32)
        obs, reward, terminated, truncated, info = env.step(action_value)
        if i % sample_every == 0 or i == steps or terminated or truncated:
            samples.append(
                {
                    "step": i,
                    "obs": obs.astype(float).tolist(),
                    "reward": float(reward),
                    "episode_reward": float(info["reward"]),
                    "position": [float(v) for v in info["position"]],
                    "angle": float(info["angle"]),
                    "checkpoint": int(info["checkpoint"]),
                    "offroad_time": float(info["offroad_time"]),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                }
            )
        if terminated or truncated:
            break
    env.close()
    return {
        "name": name,
        "seed": seed,
        "overrides": overrides,
        "actions": actions,
        "samples": samples,
    }


def main() -> None:
    runs = [
        record("vector-int-seed", 42, {}),
        record("vector-string-seed", "benchmark-golden", {}),
        record("vector-no-curriculum", 7, {"road_width": 10.0, "track_complexity": 0.6}),
        record("discrete", 3, {"action_mode": "discrete"}),
        record("combined-sensor", 11, {"observation_mode": "combined"}),
        # Longer runs that reach checkpoints and end by termination.
        record("heuristic-gates", 101, {}, steps=3000, sample_every=100, heuristic=True),
        record("heuristic-string", "benchmark-7", {}, steps=3000, sample_every=100,
               heuristic=True),
    ]
    with open(sys.argv[1], "w", encoding="utf-8") as stream:
        json.dump({"recorded_with": "city-drive-rl 0.1.0", "runs": runs}, stream)
        stream.write("\n")


if __name__ == "__main__":
    main()
