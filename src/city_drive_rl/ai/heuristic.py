"""
Checkpoint-seeking heuristic agent.

A simple, dependency-free baseline controller that steers the car toward
the next checkpoint using the vector observation's checkpoint features.
It is intentionally modest: it demonstrates the agent interface, provides
a meaningful (non-random) baseline for evaluation, and needs no training.

Requires vector or combined observations, because it reads the
next-checkpoint features of the vector layout (see
:func:`city_drive_rl.ai.training_env.vector_observation_layout`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from city_drive_rl.ai.training_env import ObservationMode

__all__ = ["CheckpointHeuristicAgent"]

# Indices of the next-checkpoint block inside the vector observation.
_DIST_TO_CP = 14
_ALIGN_TO_CP = 15
_LATERAL_TO_CP = 16


class CheckpointHeuristicAgent:
    """
    Pure-pursuit-style controller over the vector observation.

    Parameters
    ----------
    action_space:
        The environment's action space; used to decide whether to emit
        continuous or discrete actions.
    observation_mode:
        The environment's observation mode.  ``SENSOR`` observations do
        not contain checkpoint features and are rejected.

    Notes
    -----
    Steering is proportional to the lateral component of the direction to
    the next gate; throttle drops (and brakes apply) when the gate is
    behind the car.  The controller reads only the observation it is
    given, so it works across independently created environments.
    """

    def __init__(self, action_space: Any, observation_mode: Any = ObservationMode.VECTOR) -> None:
        if isinstance(observation_mode, str):
            observation_mode = ObservationMode(observation_mode)
        if observation_mode is ObservationMode.SENSOR:
            raise ValueError(
                "CheckpointHeuristicAgent needs the vector observation block; "
                "sensor-only observations do not contain checkpoint features."
            )
        self.action_space = action_space
        self.observation_mode = observation_mode
        self._discrete = not hasattr(action_space, "shape") or len(
            getattr(action_space, "shape", ())
        ) == 0

    def act(self, obs: np.ndarray) -> np.ndarray | int:
        """
        Choose an action for ``obs``.

        Returns a 3-float array in continuous mode or an integer in
        ``[0, 4]`` in discrete mode.
        """
        obs = np.asarray(obs, dtype=np.float64).ravel()
        if obs.size < _LATERAL_TO_CP + 1:
            raise ValueError(
                f"Heuristic agent requires at least {_LATERAL_TO_CP + 1} observation "
                f"features, got {obs.size}."
            )

        lateral = float(obs[_LATERAL_TO_CP])   # +1 = gate to the right
        alignment = float(obs[_ALIGN_TO_CP])   # +1 = gate straight ahead
        distance = float(obs[_DIST_TO_CP])     # normalized by 200 m
        speed = float(obs[0]) if obs.size > 0 else 0.0  # normalized by 100 m/s

        steering = float(np.clip(lateral * 2.5, -1.0, 1.0))
        if alignment >= -0.2:
            throttle, brake = 1.0, 0.0
        elif speed > 0.3:
            throttle, brake = 0.0, 0.6
        else:
            throttle, brake = 0.5, 0.0
        # Ease off when the target is very close and still offset.
        if distance < 0.05 and abs(lateral) > 0.4:
            throttle = min(throttle, 0.4)

        if self._discrete:
            if steering < -0.35:
                return 0  # left
            if steering > 0.35:
                return 1  # right
            if brake > 0.0:
                return 3  # brake
            if throttle > 0.5:
                return 2  # accelerate
            return 4  # coast
        return np.array([steering, throttle, brake], dtype=np.float32)
