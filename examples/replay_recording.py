#!/usr/bin/env python3
"""
Record telemetry for a short episode, export it, and play the replay back.

Run with::

    python examples/replay_recording.py

Replays are plain JSON with an explicit format version.  Only load replay
files you trust — see ``docs/security.md``.
"""

from __future__ import annotations

import tempfile

import numpy as np

from city_drive_rl import RacingEnv, TrainingConfig
from city_drive_rl.core.config import load_config
from city_drive_rl.telemetry.telemetry import (
    REPLAY_FORMAT_VERSION,
    ReplayPlayer,
    TelemetryRecorder,
)


def main() -> None:
    config = TrainingConfig()
    config.curriculum["enabled"] = False
    env = RacingEnv(config=config, game_config=load_config())
    try:
        obs, info = env.reset(seed="replay-demo")
        with tempfile.TemporaryDirectory() as tmp:
            recorder = TelemetryRecorder(
                {
                    "enabled": True,
                    "log_frequency": 1,
                    "export_format": "json",
                    "include_actions": True,
                    "include_rewards": True,
                },
                output_dir=tmp,
            )
            recorder.start_recording(
                seed="replay-demo",
                mode="training",
                track_config={"num_laps": env.track.num_laps},
                vehicle_config={"preset": "balanced"},
                physics_config={},
                ai_config={},
                training_config={"observation_mode": "vector"},
                participants=[{"name": "player"}],
            )

            for _ in range(120):
                action = np.zeros(3, dtype=np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                recorder.record_frame(
                    {
                        "time": info["race_time"],
                        "position": list(info["position"]),
                        "angle": info["angle"],
                        "speed": info["speed"],
                        "reward": reward,
                        "total_reward": info["reward"],
                        "action": list(action),
                        "lap": info["laps_completed"],
                        "checkpoint": info["checkpoint"],
                    }
                )
                if terminated or truncated:
                    break

            saved = recorder.finish_recording({"steps": info["step"]})
            print(f"saved replay (format {REPLAY_FORMAT_VERSION}): {saved}")

            player = ReplayPlayer.load(saved)
            frame = player.get_frame(0)
            print(f"played back {len(player.replay_data.frames)} frames; "
                  f"first position={frame.position}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
