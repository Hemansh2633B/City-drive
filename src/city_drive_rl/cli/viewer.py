"""
Interactive single-agent training viewer (``city-drive-view``).

Runs the Gymnasium environment with a live pygame window so you can watch
a policy drive.  The built-in ``heuristic`` agent follows the racing line
toward each checkpoint; ``random`` is only a smoke test.  Rendering uses
the environment's own top-down viewer (``render_mode="human"``).

Requires the ``render`` extra: ``python -m pip install 'city-drive-rl[render]'``.
"""

from __future__ import annotations

import argparse
import sys

from city_drive_rl.ai.heuristic import CheckpointHeuristicAgent
from city_drive_rl.ai.training_env import (
    ActionMode,
    ObservationMode,
    RacingEnv,
    TrainingConfig,
)
from city_drive_rl.core.config import load_config

__all__ = ["main", "parse_args"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the viewer."""
    parser = argparse.ArgumentParser(
        description="Watch a policy drive the City Drive training environment."
    )
    parser.add_argument(
        "--seed", type=str, default="12345",
        help="Integer or text seed (same seed reproduces the same track)",
    )
    parser.add_argument(
        "--agent", choices=["heuristic", "random"], default="heuristic",
        help="heuristic follows checkpoints; random is a smoke test",
    )
    parser.add_argument(
        "--max-steps", type=int, default=0,
        help="Stop after N environment steps (0 = run until the window is closed)",
    )
    parser.add_argument(
        "--theme",
        choices=["asphalt", "desert", "snow", "grassland", "neon", "industrial", "dirt"],
        default="asphalt",
        help="Track theme",
    )
    parser.add_argument(
        "--obs-mode", choices=["vector", "sensor", "combined"], default="vector",
        help="Observation mode (heuristic requires vector/combined)",
    )
    parser.add_argument(
        "--dynamics", choices=["v2", "legacy"], default="v2",
        help="v2, or legacy to reproduce city-drive-rl 0.1.0",
    )
    parser.add_argument(
        "--config", default=None, help="Optional YAML config file"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the viewer until the window is closed (or ``--max-steps``)."""
    args = parse_args(argv)
    if args.max_steps < 0:
        print("--max-steps must be >= 0", file=sys.stderr)
        return 2

    game_config = load_config(args.config)
    make_config = TrainingConfig.legacy if args.dynamics == "legacy" else TrainingConfig
    config = make_config(
        observation_mode=ObservationMode(args.obs_mode),
        action_mode=ActionMode.CONTINUOUS,
        track_theme=args.theme,
    )
    config.curriculum["enabled"] = False

    try:
        env = RacingEnv(config=config, game_config=game_config, render_mode="human")
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    obs, info = env.reset(seed=args.seed)
    agent = CheckpointHeuristicAgent(env.action_space, config.observation_mode)

    seed_label = args.seed
    if args.agent == "random":
        print("City Drive | training viewer (random agent — smoke test only)")
    else:
        print("City Drive | training viewer (checkpoint heuristic)")
    print(f"Seed: {seed_label}   Track valid: {info['track_valid']}")
    print("Close the window to stop.")

    steps = 0
    episodes = 0
    try:
        while args.max_steps == 0 or steps < args.max_steps:
            action = (
                env.action_space.sample()
                if args.agent == "random"
                else agent.act(obs)
            )
            obs, reward, terminated, truncated, info = env.step(action)
            env.render()
            steps += 1
            if terminated or truncated:
                episodes += 1
                print(
                    f"Episode {episodes} done at step {steps}: "
                    f"reward={info['reward']:.1f}, laps={info['laps_completed']}"
                )
                obs, info = env.reset()
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
