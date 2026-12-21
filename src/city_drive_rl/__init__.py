"""
City Drive RL — a seeded 2D driving environment for Gymnasium and
reinforcement learning.

Importing this package registers the environment under
:data:`ENV_ID` (``"CityDrive-v0"``), so the standard workflow works::

    import gymnasium as gym
    import city_drive_rl

    env = gym.make(city_drive_rl.ENV_ID)
    observation, info = env.reset(seed=42)

The primary public API is re-exported here; everything else lives in the
documented subpackages (``city_drive_rl.core``, ``.track``,
``.vehicles``, ``.ai``, ``.modes``, ``.telemetry``, ``.cli``).

Importing :mod:`city_drive_rl` requires only the core dependencies
(NumPy, Gymnasium, PyYAML).  Pygame and Stable-Baselines3 are optional
and imported only by the features that need them.
"""

from gymnasium.envs.registration import register, registry

from city_drive_rl.ai.training_env import (
    VECTOR_OBSERVATION_SIZE,
    ActionMode,
    ObservationMode,
    RacingEnv,
    TrainingConfig,
    make_racing_env,
    vector_observation_layout,
)

ENV_ID = "CityDrive-v0"

# Register exactly once per process.  Repeated imports (or registration
# checks by tooling) must not raise duplicate-registration errors.
if ENV_ID not in registry:
    register(
        id=ENV_ID,
        entry_point="city_drive_rl:RacingEnv",
        order_enforce=True,
        disable_env_checker=False,
    )

__all__ = [
    "ENV_ID",
    "ActionMode",
    "ObservationMode",
    "RacingEnv",
    "TrainingConfig",
    "make_racing_env",
    "VECTOR_OBSERVATION_SIZE",
    "vector_observation_layout",
]
