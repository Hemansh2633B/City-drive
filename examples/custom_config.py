#!/usr/bin/env python3
"""
Load the packaged configuration, apply overrides, and build a custom
environment (sensor observations, discrete actions, snow track).

Run with::

    python examples/custom_config.py
"""

from __future__ import annotations

from city_drive_rl import ActionMode, ObservationMode, RacingEnv, TrainingConfig
from city_drive_rl.core.config import load_config
from city_drive_rl.track.generator import TrackGenerator, TrackGeneratorConfig


def main() -> None:
    # 1. The packaged default, with an override fragment.
    game_config = load_config()
    print(f"default theme: {game_config.track.theme}, "
          f"fixed_dt: {game_config.game.fixed_dt}")

    # 2. Generate a track directly with explicit parameters.
    generator = TrackGenerator(TrackGeneratorConfig())
    track = generator.generate("custom-demo", theme="snow", complexity=0.7)
    print(f"track valid={track.is_valid} length={track.total_length:.0f} m "
          f"checkpoints={len(track.checkpoints)}")

    # 3. Environment with a different observation/action contract.
    config = TrainingConfig(
        observation_mode=ObservationMode.SENSOR,
        action_mode=ActionMode.DISCRETE,
        track_theme="snow",
        track_complexity=0.7,
    )
    config.sensor_config["num_rays"] = 24
    config.curriculum["enabled"] = False

    env = RacingEnv(config=config, game_config=game_config)
    try:
        obs, info = env.reset(seed="custom-demo")
        print(f"obs shape={obs.shape} action_space={env.action_space}")
        obs, reward, terminated, truncated, info = env.step(2)  # accelerate
        print(f"step reward={reward:.3f} terminated={terminated} truncated={truncated}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
