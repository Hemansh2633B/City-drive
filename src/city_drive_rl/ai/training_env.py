"""
Gymnasium-compatible single-agent racing environment.

This is the main public interface of :mod:`city_drive_rl`.  The
environment registers itself under :data:`city_drive_rl.ENV_ID` when the
package is imported, so the standard workflow works::

    import gymnasium as gym
    import city_drive_rl

    env = gym.make(city_drive_rl.ENV_ID)
    obs, info = env.reset(seed=42)

Observation modes
-----------------
``vector`` (default)
    Fixed 80-float driving state (see :func:`vector_observation_layout`).
``sensor``
    ``num_rays`` raycast distances plus 6 vehicle-state values.
``combined``
    Vector features concatenated with the sensor features.
``image``
    Deliberately unsupported: :class:`RacingEnv` raises ``ValueError``
    rather than returning placeholder images.

Action modes
------------
``continuous`` (default)
    ``Box([-1, 0, 0], [1, 1, 1])`` — steering, throttle, brake.
``discrete``
    ``Discrete(5)`` — left, right, accelerate, brake, coast.

Determinism
-----------
Given the same seed and configuration, track generation, spawn pose and
Gymnasium's ``np_random`` stream are reproducible.  See
``docs/determinism.md`` for the exact guarantees.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from city_drive_rl.core.config import Config, SimulationContext, load_config
from city_drive_rl.core.math import (
    Vec2,
    vec2,
    vec2_dot,
    vec2_length,
    vec2_normalize,
    vec2_sub,
)
from city_drive_rl.core.physics import PhysicsWorld, RigidBody
from city_drive_rl.track.generator import SUPPORTED_THEMES, TrackGenerator, TrackGeneratorConfig
from city_drive_rl.track.geometry import TrackGeometry
from city_drive_rl.track.track import Track
from city_drive_rl.vehicles.dynamics import GRAVITY
from city_drive_rl.vehicles.presets import get_vehicle_preset, list_vehicle_presets
from city_drive_rl.vehicles.vehicle import DYNAMICS_MODELS, Vehicle, create_vehicle_body

__all__ = [
    "ObservationMode",
    "ActionMode",
    "TrainingConfig",
    "RacingEnv",
    "make_racing_env",
    "BEHAVIOUR_VERSIONS",
    "VECTOR_OBSERVATION_SIZE",
    "vector_observation_layout",
]

#: Number of features produced by the ``vector`` observation mode.
VECTOR_OBSERVATION_SIZE = 80

#: Values of ``TrainingConfig.reward_version`` and ``observation_version``.
BEHAVIOUR_VERSIONS: tuple[str, ...] = ("v2", "legacy")

#: Speed (m/s) against the track direction that counts as wrong-way driving.
WRONG_WAY_SPEED = 2.0


class ObservationMode(Enum):
    """Supported observation representations."""

    VECTOR = "vector"
    SENSOR = "sensor"
    IMAGE = "image"  # rejected by RacingEnv (no real camera implementation)
    COMBINED = "combined"


class ActionMode(Enum):
    """Supported action representations."""

    CONTINUOUS = "continuous"
    DISCRETE = "discrete"


#: Reward keys consumed by :class:`RacingEnv` (any other key is rejected).
REWARD_KEYS: tuple[str, ...] = (
    "progress_per_meter",
    "checkpoint_bonus",
    "lap_bonus",
    "speed_bonus_factor",
    "collision_penalty",
    "offroad_penalty_per_second",
    "backward_penalty",
    "spin_penalty",
    "idle_penalty",
    "wrong_way_penalty",
)

#: Termination keys consumed by :class:`RacingEnv`.
TERMINATION_KEYS: tuple[str, ...] = (
    "max_offroad_time",
    "max_collisions",
    "max_idle_time",
    "max_wrong_way_time",
    "min_speed_threshold",
)


def default_rewards() -> dict[str, float]:
    """Return the default reward coefficients (a fresh dict each call)."""
    return {
        "progress_per_meter": 0.1,
        "checkpoint_bonus": 10.0,
        "lap_bonus": 100.0,
        "speed_bonus_factor": 0.01,
        "collision_penalty": -5.0,
        "offroad_penalty_per_second": -2.0,
        "backward_penalty": -1.0,
        "spin_penalty": -0.5,
        "idle_penalty": -0.1,
        "wrong_way_penalty": -3.0,
    }


def default_termination() -> dict[str, Any]:
    """Return the default termination thresholds (a fresh dict each call)."""
    return {
        "max_offroad_time": 5.0,
        "max_collisions": 10,
        "max_idle_time": 10.0,
        "max_wrong_way_time": 3.0,
        "min_speed_threshold": 1.0,
    }


def vector_observation_layout() -> list[tuple[str, int]]:
    """
    Describe the layout of the 80-float ``vector`` observation.

    Returns a list of ``(feature_group, count)`` pairs in order, matching
    what ``RacingEnv`` actually emits:

    ``vehicle_state`` (14)
        ``speed/100``, ``forward_speed/100``, ``lateral_speed/50``,
        ``angular_velocity/10``, ``slip_angle``, ``is_drifting``,
        ``drift_intensity``, ``on_road``, ``surface_grip``, ``throttle``,
        ``brake``, ``steering``, ``boost_active``, ``boost_ready``.
    ``next_checkpoint`` (3)
        distance/200, cosine of the direction to the gate, lateral cosine.
    ``racing_line`` (4)
        With ``observation_version="v2"``, the reference point lies ``8 m +
        0.6 s x speed`` ahead of the car: distance/50, lateral cosine to it
        (positive: to the right), ``speed_limit/100`` (the fastest speed from
        which every corner ahead can still be taken) and signed
        ``curvature x 50`` there (positive: turning right).  With
        ``"legacy"``: distance/50, alignment cosine, ``target_speed/100`` and
        unsigned ``curvature x 50`` at a checkpoint-quantised point.
    ``progress`` (3)
        lap fraction, checkpoint fraction (of the current lap; cumulative in
        ``"legacy"``), step fraction.
    ``opponents`` (9)
        reserved for multi-agent extensions; always zero here.
    ``padding`` (47)
        zeros up to :data:`VECTOR_OBSERVATION_SIZE`.
    """
    return [
        ("vehicle_state", 14),
        ("next_checkpoint", 3),
        ("racing_line", 4),
        ("progress", 3),
        ("opponents", 9),  # reserved slots; always 0 in this environment
        ("padding", 47),
    ]


@dataclass
class TrainingConfig:
    """
    Configuration for :class:`RacingEnv`.

    Attributes
    ----------
    observation_mode:
        :class:`ObservationMode` (or its string value).
    sensor_config:
        Raycast settings for ``sensor``/``combined`` modes:
        ``num_rays`` (int >= 1), ``max_distance`` (metres > 0) and
        ``angles`` (list of radians offsets relative to the car's heading,
        must have length ``num_rays``; ``None`` = evenly spaced).
    action_mode:
        :class:`ActionMode` (or its string value).
    rewards:
        Reward coefficients; must contain exactly the keys in
        :data:`REWARD_KEYS`.
    termination:
        Episode-ending thresholds; must contain exactly the keys in
        :data:`TERMINATION_KEYS`.
    max_episode_steps:
        Step budget per episode (truncation).
    max_race_time:
        Simulated seconds per episode (truncation).
    track_theme, track_complexity, road_width:
        Default track generation parameters; individually overridable
        through ``reset(options={...})``.
    curriculum:
        Optional curriculum learning.  ``enabled`` toggles it; ``stages``
        is a list of dicts with ``name``, ``complexity``,
        ``road_width_multiplier`` and ``speed_multiplier``.
    dynamics:
        Vehicle physics model: ``"v2"`` (default) or ``"legacy"`` (0.1.0).
        See :mod:`city_drive_rl.vehicles.vehicle`.
    reward_version:
        ``"v2"`` (default): progress is distance gained along the track and
        only pays on the road, the speed bonus is per second, and wrong-way
        means moving against the track.  ``"legacy"`` reproduces 0.1.0.
    observation_version:
        ``"v2"`` (default): the features described in
        :func:`vector_observation_layout`, and sensor rays measure the
        distance to the road edges.  ``"legacy"`` reproduces 0.1.0, whose
        rays always read 1.0 (the track has no walls).
    vehicle_preset:
        Name of the car to drive (see
        :func:`~city_drive_rl.vehicles.presets.list_vehicle_presets`).

    Raises
    ------
    ValueError
        From :meth:`validate` when any field is out of range or contains
        unknown keys.
    """

    #: Field values that reproduce 0.1.0 behaviour (see :meth:`legacy`).
    LEGACY_SETTINGS: ClassVar[dict[str, Any]] = {
        "dynamics": "legacy",
        "reward_version": "legacy",
        "observation_version": "legacy",
    }

    observation_mode: ObservationMode = ObservationMode.VECTOR
    sensor_config: dict[str, Any] = field(
        default_factory=lambda: {
            "num_rays": 16,
            "max_distance": 50.0,
            "angles": None,
        }
    )
    action_mode: ActionMode = ActionMode.CONTINUOUS
    rewards: dict[str, float] = field(default_factory=default_rewards)
    termination: dict[str, Any] = field(default_factory=default_termination)
    max_episode_steps: int = 10000
    max_race_time: float = 300.0
    track_theme: str = "asphalt"
    track_complexity: float | None = None
    road_width: float | None = None
    curriculum: dict[str, Any] = field(
        default_factory=lambda: {
            "enabled": True,
            "stages": [
                {"name": "easy", "complexity": 0.2, "road_width_multiplier": 1.5,
                 "speed_multiplier": 0.6},
                {"name": "medium", "complexity": 0.4, "road_width_multiplier": 1.2,
                 "speed_multiplier": 0.8},
                {"name": "hard", "complexity": 0.6, "road_width_multiplier": 1.0,
                 "speed_multiplier": 1.0},
                {"name": "expert", "complexity": 0.8, "road_width_multiplier": 0.8,
                 "speed_multiplier": 1.2},
            ],
        }
    )
    dynamics: str = "v2"
    vehicle_preset: str = "balanced"
    reward_version: str = "v2"
    observation_version: str = "v2"

    @classmethod
    def legacy(cls, **overrides: Any) -> TrainingConfig:
        """
        Return a configuration that reproduces city-drive-rl 0.1.0.

        Every behaviour change made after 0.1.0 is switched back to the old
        behaviour, so seeded runs, and models trained on 0.1.0, behave as
        before.  ``overrides`` set any other field.
        """
        return cls(**{**cls.LEGACY_SETTINGS, **overrides})

    def __post_init__(self) -> None:
        # Coerce string modes for convenience (e.g. gym.make kwargs).
        if isinstance(self.observation_mode, str):
            self.observation_mode = ObservationMode(self.observation_mode)
        if isinstance(self.action_mode, str):
            self.action_mode = ActionMode(self.action_mode)
        self.validate()

    def validate(self) -> None:
        """
        Validate every field.

        Raises
        ------
        ValueError
            On unknown observation/action modes, unknown reward or
            termination keys, missing required keys, non-positive budgets,
            invalid sensor settings, unsupported track themes, or a
            malformed curriculum.
        """
        if not isinstance(self.observation_mode, ObservationMode):
            raise ValueError(
                f"observation_mode must be an ObservationMode, got {self.observation_mode!r}"
            )
        if not isinstance(self.action_mode, ActionMode):
            raise ValueError(f"action_mode must be an ActionMode, got {self.action_mode!r}")
        if self.dynamics not in DYNAMICS_MODELS:
            raise ValueError(
                f"Unknown dynamics {self.dynamics!r}. Supported: {list(DYNAMICS_MODELS)}"
            )
        for name in ("reward_version", "observation_version"):
            value = getattr(self, name)
            if value not in BEHAVIOUR_VERSIONS:
                raise ValueError(
                    f"Unknown {name} {value!r}. Supported: {list(BEHAVIOUR_VERSIONS)}"
                )
        if self.vehicle_preset not in list_vehicle_presets():
            raise ValueError(
                f"Unknown vehicle_preset {self.vehicle_preset!r}. "
                f"Available: {list_vehicle_presets()}"
            )

        if not isinstance(self.max_episode_steps, int) or self.max_episode_steps < 1:
            raise ValueError(
                f"max_episode_steps must be an int >= 1, got {self.max_episode_steps!r}"
            )
        if not isinstance(self.max_race_time, (int, float)) or not math.isfinite(
            self.max_race_time
        ) or self.max_race_time <= 0:
            raise ValueError(
                f"max_race_time must be a finite number > 0, got {self.max_race_time!r}"
            )

        if self.track_theme not in SUPPORTED_THEMES:
            raise ValueError(
                f"Unknown track_theme {self.track_theme!r}. "
                f"Supported themes: {list(SUPPORTED_THEMES)}"
            )
        for name, value in (
            ("track_complexity", self.track_complexity),
            ("road_width", self.road_width),
        ):
            if value is not None and (
                not isinstance(value, (int, float)) or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number or None, got {value!r}")
        if self.track_complexity is not None and not 0.0 <= self.track_complexity <= 1.0:
            raise ValueError(
                f"track_complexity must be in [0, 1], got {self.track_complexity}"
            )
        if self.road_width is not None and self.road_width <= 0:
            raise ValueError(f"road_width must be > 0, got {self.road_width}")

        # Rewards
        if not isinstance(self.rewards, dict):
            raise ValueError(f"rewards must be a dict, got {type(self.rewards).__name__}")
        unknown = sorted(set(self.rewards) - set(REWARD_KEYS))
        if unknown:
            raise ValueError(
                f"Unknown reward keys: {unknown}. Supported keys: {list(REWARD_KEYS)}"
            )
        missing = sorted(set(REWARD_KEYS) - set(self.rewards))
        if missing:
            raise ValueError(f"Missing reward keys: {missing}")
        for key, value in self.rewards.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(
                value
            ):
                raise ValueError(f"rewards[{key!r}] must be a finite number, got {value!r}")

        # Termination
        if not isinstance(self.termination, dict):
            raise ValueError(
                f"termination must be a dict, got {type(self.termination).__name__}"
            )
        unknown = sorted(set(self.termination) - set(TERMINATION_KEYS))
        if unknown:
            raise ValueError(
                f"Unknown termination keys: {unknown}. Supported keys: {list(TERMINATION_KEYS)}"
            )
        missing = sorted(set(TERMINATION_KEYS) - set(self.termination))
        if missing:
            raise ValueError(f"Missing termination keys: {missing}")
        for key, value in self.termination.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(
                value
            ):
                raise ValueError(
                    f"termination[{key!r}] must be a finite number, got {value!r}"
                )
            if value <= 0:
                raise ValueError(f"termination[{key!r}] must be > 0, got {value!r}")

        # Sensor config
        if not isinstance(self.sensor_config, dict):
            raise ValueError(
                f"sensor_config must be a dict, got {type(self.sensor_config).__name__}"
            )
        allowed_sensor = {"num_rays", "max_distance", "angles"}
        unknown = sorted(set(self.sensor_config) - allowed_sensor)
        if unknown:
            raise ValueError(
                f"Unknown sensor_config keys: {unknown}. Supported keys: {sorted(allowed_sensor)}"
            )
        num_rays = self.sensor_config.get("num_rays", 16)
        if not isinstance(num_rays, int) or isinstance(num_rays, bool) or num_rays < 1:
            raise ValueError(f"sensor_config['num_rays'] must be an int >= 1, got {num_rays!r}")
        max_distance = self.sensor_config.get("max_distance", 50.0)
        if (
            not isinstance(max_distance, (int, float))
            or isinstance(max_distance, bool)
            or not math.isfinite(max_distance)
            or max_distance <= 0
        ):
            raise ValueError(
                "sensor_config['max_distance'] must be a finite number > 0, "
                f"got {max_distance!r}"
            )
        angles = self.sensor_config.get("angles")
        if angles is not None:
            if not isinstance(angles, (list, tuple)):
                raise ValueError(
                    f"sensor_config['angles'] must be a list of radians or None, got "
                    f"{type(angles).__name__}"
                )
            if len(angles) != num_rays:
                raise ValueError(
                    "sensor_config['angles'] length must equal num_rays "
                    f"({len(angles)} != {num_rays}); set angles to None for even spacing."
                )
            for angle in angles:
                if not isinstance(angle, (int, float)) or not math.isfinite(angle):
                    raise ValueError(
                        f"sensor_config['angles'] entries must be finite numbers, got {angle!r}"
                    )

        # Curriculum
        if not isinstance(self.curriculum, dict):
            raise ValueError(
                f"curriculum must be a dict, got {type(self.curriculum).__name__}"
            )
        if "enabled" not in self.curriculum or "stages" not in self.curriculum:
            raise ValueError("curriculum must contain 'enabled' and 'stages' keys.")
        if not isinstance(self.curriculum["enabled"], bool):
            raise ValueError("curriculum['enabled'] must be a bool.")
        stages = self.curriculum["stages"]
        if not isinstance(stages, list) or not stages:
            raise ValueError("curriculum['stages'] must be a non-empty list.")
        required_stage = {"name", "complexity", "road_width_multiplier", "speed_multiplier"}
        for i, stage in enumerate(stages):
            if not isinstance(stage, dict):
                raise ValueError(f"curriculum['stages'][{i}] must be a dict.")
            unknown = sorted(set(stage) - required_stage)
            if unknown:
                raise ValueError(
                    f"Unknown curriculum stage keys {unknown} in stage {i}; "
                    f"supported: {sorted(required_stage)}"
                )
            missing = sorted(required_stage - set(stage))
            if missing:
                raise ValueError(f"Curriculum stage {i} missing keys: {missing}")
            for key in ("complexity", "road_width_multiplier", "speed_multiplier"):
                value = stage[key]
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError(
                        f"curriculum['stages'][{i}][{key!r}] must be finite and > 0, "
                        f"got {value!r}"
                    )
            if not 0.0 <= stage["complexity"] <= 1.0:
                raise ValueError(
                    f"curriculum['stages'][{i}]['complexity'] must be in [0, 1], "
                    f"got {stage['complexity']}"
                )


class RacingEnv(gym.Env):
    """
    Single-agent Gymnasium racing environment.

    Parameters
    ----------
    config:
        :class:`TrainingConfig`; a fresh default is built when omitted.
    game_config:
        Simulation :class:`~city_drive_rl.core.config.Config`; the packaged
        default is loaded on first ``reset()`` when omitted.
    render_mode:
        ``None`` (headless, default), ``"human"`` (pygame window) or
        ``"rgb_array"`` (return RGB frames).  Both rendering modes require
        the ``render`` extra (``pip install 'city-drive-rl[render]'``).

    Raises
    ------
    ValueError
        For unsupported observation/render modes or invalid configuration.
    RuntimeError
        If a rendering mode is requested without pygame installed.

    Notes
    -----
    * ``reset(seed=...)`` accepts ints and strings; string seeds are
      hashed deterministically for Gymnasium's RNG while the original seed
      drives track generation and appears in ``info["seed"]``.
    * After an episode ends, further ``step()`` calls raise
      ``gymnasium.error.ResetNeeded`` unless ``reset()`` is called first
      (enforced by Gymnasium's order-enforcing wrapper when created via
      ``gym.make``; direct construction also checks explicitly).
    * ``close()`` is idempotent.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        config: TrainingConfig | None = None,
        game_config: Config | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if config is None:
            config = TrainingConfig()
        if not isinstance(config, TrainingConfig):
            raise TypeError(f"config must be a TrainingConfig, got {type(config).__name__}.")
        if game_config is not None and not isinstance(game_config, Config):
            raise TypeError(
                f"game_config must be a Config or None, got {type(game_config).__name__}."
            )
        if render_mode not in (None, "human", "rgb_array"):
            raise ValueError(
                f"render_mode must be None, 'human', or 'rgb_array', got {render_mode!r}"
            )
        if config.observation_mode is ObservationMode.IMAGE:
            raise ValueError(
                "Image observations are not implemented yet. Use 'vector', "
                "'sensor', or 'combined' so the policy never trains on placeholder images."
            )
        if render_mode is not None:
            try:
                import pygame  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    f"render_mode={render_mode!r} requires pygame. Install it with: "
                    "python -m pip install 'city-drive-rl[render]'"
                ) from exc

        # Re-run validation to catch post-construction mutations.
        config.validate()

        self.train_config = config
        self.game_config = game_config
        self.render_mode = render_mode
        #: Opponent vehicles; always empty in this single-agent environment.
        self.opponents: list[Any] = []
        self._episode_done = True  # reset() required before first step()
        self._episode_truncated = False
        self._end_reason: str | None = None

        # Simulation state (populated on reset)
        self.sim_context: SimulationContext | None = None
        self.physics_world: PhysicsWorld | None = None
        self.track: Track | None = None
        self._centerline_np: np.ndarray | None = None
        self._centerline_segments: np.ndarray | None = None
        self._centerline_segment_len_sq: np.ndarray | None = None
        self.track_generator: TrackGenerator | None = None
        self.vehicle: Vehicle | None = None
        self.vehicle_body: RigidBody | None = None
        self._geometry: TrackGeometry | None = None
        self._track_s = 0.0
        self._progress_delta = 0.0

        # Episode state
        self.current_step = 0
        self.episode_reward = 0.0
        self.last_checkpoint = 0
        self.checkpoints_crossed = 0
        self.laps_completed = 0
        self.wrong_way_time = 0.0
        self.idle_time = 0.0
        self.offroad_time = 0.0
        self.total_offroad_time = 0.0
        self.step_collisions = 0
        self.total_collisions = 0
        self.last_position = vec2(0.0, 0.0)
        self.best_lap_time = float("inf")
        self.current_lap_time = 0.0
        self.lap_times: list[float] = []
        self.curriculum_stage = 0

        # Telemetry
        self.telemetry_buffer: list[dict[str, Any]] = []
        self.telemetry_enabled = True

        # Viewer resources
        self._render_surface = None
        self._render_font = None
        self._render_small_font = None
        self._render_clock = None

        self._define_spaces()

    # ------------------------------------------------------------------
    # Spaces
    # ------------------------------------------------------------------
    def _define_spaces(self) -> None:
        """Define the action space and the (static) observation space."""
        if self.train_config.action_mode is ActionMode.CONTINUOUS:
            self.action_space = spaces.Box(
                low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
                high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            )
        else:
            # 0=left, 1=right, 2=accelerate, 3=brake, 4=coast
            self.action_space = spaces.Discrete(5)

        mode = self.train_config.observation_mode
        num_rays = int(self.train_config.sensor_config.get("num_rays", 16))
        vector_low, vector_high = self._vector_obs_bounds()
        if mode is ObservationMode.VECTOR:
            low, high = vector_low, vector_high
        elif mode is ObservationMode.SENSOR:
            # Ray readings are normalised to [0, 1]; the trailing
            # vehicle-state values reuse the vector block's bounds.
            state_low = np.array([-10.0, -10.0, -10.0, -10.0, -2.0, 0.0], np.float32)
            state_high = np.array([10.0, 10.0, 10.0, 10.0, 2.0, 1.0], np.float32)
            low = np.concatenate([np.zeros(num_rays, np.float32), state_low])
            high = np.concatenate([np.ones(num_rays, np.float32), state_high])
        else:  # COMBINED (IMAGE rejected in __init__)
            state_low = np.array([-10.0, -10.0, -10.0, -10.0, -2.0, 0.0], np.float32)
            state_high = np.array([10.0, 10.0, 10.0, 10.0, 2.0, 1.0], np.float32)
            low = np.concatenate(
                [vector_low, np.zeros(num_rays, np.float32), state_low]
            )
            high = np.concatenate(
                [vector_high, np.ones(num_rays, np.float32), state_high]
            )
        self.observation_space = spaces.Box(
            low=np.asarray(low, dtype=np.float32),
            high=np.asarray(high, dtype=np.float32),
            dtype=np.float32,
        )

    def _vector_obs_bounds(self):
        """
        Finite (low, high) arrays matching :func:`vector_observation_layout`.

        Ranges are exact where the feature is naturally bounded (flags,
        normalised controls, angles) and generously finite where physics
        could spike (speeds, distances, curvature).
        """
        n = VECTOR_OBSERVATION_SIZE
        # 1e6 is far beyond any physical value (metres or seconds) and
        # keeps the space fully finite, as gymnasium's checker prefers.
        big = 1.0e6
        low = np.full(n, -1.0, dtype=np.float32)
        high = np.full(n, 1.0, dtype=np.float32)
        # Vehicle state (14)
        low[0], high[0] = 0.0, 10.0        # speed / 100
        low[1], high[1] = -10.0, 10.0      # forward speed / 100 (can reverse)
        low[2], high[2] = -10.0, 10.0      # lateral speed / 50
        low[3], high[3] = -10.0, 10.0      # angular velocity / 10
        low[4], high[4] = -2.0, 2.0        # slip angle (atan2 range)
        low[5], high[5] = 0.0, 1.0         # is_drifting flag
        low[6], high[6] = 0.0, 2.0         # drift intensity (headroom)
        low[7], high[7] = 0.0, 1.0         # on_road flag
        low[8], high[8] = 0.0, 1.0         # surface grip
        low[9], high[9] = 0.0, 1.0         # throttle
        low[10], high[10] = 0.0, 1.0       # brake
        low[12], high[12] = 0.0, 1.0       # boost active
        low[13], high[13] = 0.0, 1.0       # boost ready
        # Next checkpoint (3)
        low[14], high[14] = 0.0, big        # distance / 200
        # Racing line (4)
        low[17], high[17] = 0.0, big        # distance / 50
        low[19], high[19] = 0.0, 10.0      # target speed / 100
        low[20], high[20] = -50.0, 50.0    # curvature x 50
        # Progress (3)
        low[21], high[21] = 0.0, 1.0       # lap fraction
        low[22], high[22] = 0.0, 1.0       # checkpoint fraction
        low[23], high[23] = 0.0, 1.0       # step fraction
        # Opponents + padding always emit exactly 0.0; the bounds stay
        # slightly open so no dimension is degenerate (low == high).
        low[24:], high[24:] = -1.0, 1.0
        return low, high

    # ------------------------------------------------------------------
    # Reset / step
    # ------------------------------------------------------------------
    def reset(
        self, *, seed: int | str | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """
        Start a new episode.

        Parameters
        ----------
        seed:
            Integer or string seed.  The same seed and configuration
            reproduce the same track and spawn.  When omitted (and not
            supplied via ``options``), a new seed is drawn from
            Gymnasium's per-environment RNG, so a seeded ``reset()``
            followed by unseeded resets stays reproducible within a run.
        options:
            Optional per-episode overrides: ``seed``, ``theme``,
            ``complexity`` (0–1), ``road_width`` (metres).

        Returns
        -------
        (observation, info)
            ``observation`` matches ``observation_space``; ``info``
            includes at least ``seed``, ``track_valid``, ``track_errors``,
            ``lap``, ``checkpoint``, ``collision_count`` and
            ``reward`` (see :meth:`_get_info` for the full list).

        Raises
        ------
        RuntimeError
            If the generated track fails validation for this seed.
        ValueError
            If ``options`` contains unknown keys or invalid values.
        """
        # Gymnasium needs an int seed; readable string seeds are hashed
        # deterministically while the original seed drives the track and
        # appears in info.  When no seed is given at all, Gymnasium's
        # per-environment RNG is left untouched and continues its sequence.
        gym_seed: int | None
        if isinstance(seed, str):
            gym_seed = int.from_bytes(hashlib.sha256(seed.encode("utf-8")).digest()[:4], "big")
        elif seed is None:
            gym_seed = None
        else:
            if isinstance(seed, (bool, np.bool_)) or not isinstance(
                seed, (int, np.integer)
            ):
                raise ValueError(
                    f"seed must be an int, str, or None, got {type(seed).__name__}."
                )
            gym_seed = int(seed)
        if gym_seed is not None:
            super().reset(seed=gym_seed)

        options = options or {}
        allowed_options = {"seed", "theme", "complexity", "road_width"}
        unknown = sorted(set(options) - allowed_options)
        if unknown:
            raise ValueError(
                f"Unknown reset options: {unknown}. Supported options: {sorted(allowed_options)}"
            )

        if seed is not None:
            episode_seed: int | str = seed if isinstance(seed, str) else int(seed)
        elif "seed" in options:
            opt_seed = options["seed"]
            if not isinstance(opt_seed, (int, str)) or isinstance(opt_seed, bool):
                raise ValueError(
                    f"options['seed'] must be an int or str, got {type(opt_seed).__name__}."
                )
            if isinstance(opt_seed, str) and gym_seed is None:
                gym_seed = int.from_bytes(
                    hashlib.sha256(opt_seed.encode("utf-8")).digest()[:4], "big"
                )
                super().reset(seed=gym_seed)
            elif isinstance(opt_seed, int) and not isinstance(opt_seed, bool) and gym_seed is None:
                super().reset(seed=int(opt_seed))
            episode_seed = opt_seed
        else:
            episode_seed = int(self.np_random.integers(0, 2**31 - 1))

        # Curriculum resolution
        complexity, road_width_mult, speed_mult = self._resolve_curriculum()

        # Simulation context / physics
        if self.game_config is None:
            self.game_config = load_config()
        self.sim_context = SimulationContext(self.game_config, episode_seed)
        self.physics_world = PhysicsWorld(self.game_config, self.sim_context.get_rng("physics"))

        # Track
        reset_options = options
        track_theme = reset_options.get("theme", self.train_config.track_theme)
        if track_theme not in SUPPORTED_THEMES:
            raise ValueError(
                f"Unknown track theme {track_theme!r}. Supported themes: {list(SUPPORTED_THEMES)}"
            )
        configured_complexity = (
            self.train_config.track_complexity
            if self.train_config.track_complexity is not None
            else complexity
        )
        track_complexity = reset_options.get("complexity", configured_complexity)
        configured_width = (
            self.train_config.road_width
            if self.train_config.road_width is not None
            else self.game_config.track.min_road_width * road_width_mult
        )
        track_width = reset_options.get("road_width", configured_width)

        self.track_generator = TrackGenerator(TrackGeneratorConfig())
        self.track = self.track_generator.generate(
            seed=episode_seed,
            theme=track_theme,
            complexity=track_complexity,
            road_width=track_width,
        )
        if not self.track.is_valid:
            raise RuntimeError(
                f"Seed {episode_seed!r} generated an invalid track: "
                + "; ".join(self.track.validation_errors)
            )

        # Cache centerline geometry for fast per-step surface queries.
        self._centerline_np = np.asarray(self.track.centerline, dtype=np.float64)
        self._centerline_segments = np.diff(self._centerline_np, axis=0)
        self._centerline_segment_len_sq = np.einsum(
            "ij,ij->i", self._centerline_segments, self._centerline_segments
        )

        # Player vehicle (single-agent environment: no opponents).
        vehicle_config = get_vehicle_preset(self.train_config.vehicle_preset)
        vehicle_config.top_speed *= speed_mult
        vehicle_config.acceleration *= speed_mult

        dynamics = self.train_config.dynamics
        self.vehicle_body = create_vehicle_body(vehicle_config, dynamics)
        self.physics_world.add_body(self.vehicle_body)
        self.vehicle = Vehicle(
            vehicle_config,
            self.vehicle_body,
            self.sim_context.get_rng("vehicle"),
            dynamics=dynamics,
        )

        spawn_pos, spawn_angle = self.track.get_spawn_position(0)
        self.vehicle.reset(spawn_pos, spawn_angle)
        self._geometry = TrackGeometry(self.track)
        self._track_s, _ = self._geometry.project(self.vehicle.state.position)
        self._progress_delta = 0.0
        surface, on_road = self._get_surface_at_position(self.vehicle.state.position)
        # Sync surface/slip data at the spawn pose before the first step.
        self.vehicle.step(self.sim_context.dt, surface, on_road)

        # Reset episode counters.
        self.current_step = 0
        self.episode_reward = 0.0
        self.last_checkpoint = len(self.track.checkpoints) - 1
        self.checkpoints_crossed = 0
        self.laps_completed = 0
        self.wrong_way_time = 0.0
        self.idle_time = 0.0
        self.offroad_time = 0.0
        self.total_offroad_time = 0.0
        self.step_collisions = 0
        self.total_collisions = 0
        self.last_position = self.vehicle.state.position.copy()
        self.best_lap_time = float("inf")
        self.current_lap_time = 0.0
        self.lap_times = []
        self.telemetry_buffer = []
        self._episode_done = False
        self._episode_truncated = False
        self._end_reason = None

        observation = self._get_observation()
        info = self._get_info()
        return observation, info

    def step(
        self, action: np.ndarray | list[float] | int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """
        Execute one environment step.

        Parameters
        ----------
        action:
            Continuous mode: array-like of 3 finite floats
            ``[steering, throttle, brake]``; values are clipped to the
            action-space bounds.  Discrete mode: an integer in ``[0, 4]``.

        Returns
        -------
        (observation, reward, terminated, truncated, info)
            Standard Gymnasium 5-tuple.  ``reward`` is always finite.

        Raises
        ------
        gymnasium.error.ResetNeeded
            If called before :meth:`reset` or after an episode ended.
        ValueError
            For wrong-shaped, non-integer, or non-finite actions.
        """
        if self._episode_done:
            raise gym.error.ResetNeeded(
                "reset() must be called before step() and after an episode ends."
            )
        if self.vehicle is None or self.sim_context is None or self.physics_world is None:
            raise RuntimeError("Environment is not initialized; call reset() first.")

        steering, throttle, brake = self._parse_action(action)

        # 1. Record inputs and accumulate forces from the current state.
        dt = self.sim_context.dt
        self.vehicle.set_input(throttle, brake, steering, boost=False)
        self.vehicle.apply_forces(dt)

        # 2. Integrate physics and resolve contacts.
        collisions = self.physics_world.step(dt)

        # 3. Sync the vehicle state at its new position.
        surface, on_road = self._get_surface_at_position(self.vehicle.state.position)
        self.vehicle.step(dt, surface, on_road)
        self._update_track_progress(dt)

        # 4. Count contacts that involve the player (may repeat per substep).
        self.step_collisions = 0
        for col in collisions:
            if col.body_a == self.vehicle_body.id or col.body_b == self.vehicle_body.id:
                self.step_collisions += 1
                self.total_collisions += 1

        # 5. Reward and episode bookkeeping.
        reward = self._calculate_reward()
        self.episode_reward += reward

        terminated, truncated, end_reason = self._check_termination()
        if terminated or truncated:
            self._end_reason = end_reason

        self.current_step += 1
        self.sim_context.advance_step()
        self.current_lap_time += dt
        self._episode_done = bool(terminated or truncated)
        self._episode_truncated = bool(truncated)

        # 6. Telemetry.
        log_frequency = max(1, int(self.game_config.telemetry.log_frequency))
        if self.telemetry_enabled and self.current_step % log_frequency == 0:
            self._log_telemetry(action, reward)

        observation = self._get_observation()
        info = self._get_info()
        return observation, float(reward), bool(terminated), bool(truncated), info

    def _parse_action(
        self, action: np.ndarray | list[float] | int
    ) -> tuple[float, float, float]:
        """Validate and convert an action to (steering, throttle, brake)."""
        if self.train_config.action_mode is ActionMode.CONTINUOUS:
            arr = np.asarray(action, dtype=np.float64)
            if arr.shape != (3,):
                raise ValueError(
                    f"Continuous action must have shape (3,) [steering, throttle, brake], "
                    f"got shape {arr.shape} for action {action!r}."
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(
                    f"Continuous action must contain only finite values, got {action!r}."
                )
            steering = float(np.clip(arr[0], -1.0, 1.0))
            throttle = float(np.clip(arr[1], 0.0, 1.0))
            brake = float(np.clip(arr[2], 0.0, 1.0))
            return steering, throttle, brake

        # Discrete
        if isinstance(action, (bool, np.bool_)):
            raise ValueError(f"Discrete action must be an integer in [0, 4], got {action!r}.")
        if isinstance(action, (np.integer, int)):
            action_int = int(action)
        else:
            arr = np.asarray(action)
            if arr.ndim == 0 and np.issubdtype(arr.dtype, np.integer):
                action_int = int(arr)
            else:
                raise ValueError(
                    f"Discrete action must be an integer in [0, 4], got {action!r} "
                    f"({type(action).__name__})."
                )
        if not 0 <= action_int <= 4:
            raise ValueError(f"Discrete action must be in [0, 4], got {action_int}.")
        # 0=left, 1=right, 2=accelerate, 3=brake, 4=coast
        if action_int == 0:
            return -1.0, 0.0, 0.0
        if action_int == 1:
            return 1.0, 0.0, 0.0
        if action_int == 2:
            return 0.0, 1.0, 0.0
        if action_int == 3:
            return 0.0, 0.0, 1.0
        return 0.0, 0.0, 0.0

    def _resolve_curriculum(self) -> tuple[float, float, float]:
        """Return (complexity, road_width_multiplier, speed_multiplier)."""
        curriculum = self.train_config.curriculum
        if not curriculum.get("enabled", False):
            return 0.35, 1.0, 1.0
        stages = curriculum.get("stages", [])
        if not stages:
            return 0.35, 1.0, 1.0
        stage_index = min(max(int(self.curriculum_stage), 0), len(stages) - 1)
        stage = stages[stage_index]
        return (
            float(stage["complexity"]),
            float(stage["road_width_multiplier"]),
            float(stage["speed_multiplier"]),
        )

    # ------------------------------------------------------------------
    # Surface / observation / reward helpers
    # ------------------------------------------------------------------
    def _get_surface_at_position(self, position: Vec2) -> tuple[str, bool]:
        """
        Determine the surface name and on-road flag at ``position``.

        Returns ``(theme, True)`` within half the road width (with a 10%
        tolerance band) and ``(theme + "_offroad", False)`` outside it, so
        the vehicle picks up the theme's off-road grip penalty.
        """
        if self.track is None or self._centerline_np is None:
            return "asphalt", True

        starts = self._centerline_np[:-1]
        segments = self._centerline_segments
        relative = np.asarray(position, dtype=np.float64)[None, :] - starts
        denom = np.maximum(self._centerline_segment_len_sq, 1e-12)
        fractions = np.clip(np.einsum("ij,ij->i", relative, segments) / denom, 0.0, 1.0)
        closest = starts + fractions[:, None] * segments
        min_dist = float(
            np.min(np.linalg.norm(np.asarray(position, dtype=np.float64)[None, :] - closest, axis=1))
        )

        half_width = self.track.road_width * 0.5
        on_road = min_dist <= half_width * 1.1
        if on_road:
            return self.track.theme, True
        return str(self.track.theme_data.get("offroad_surface", f"{self.track.theme}_offroad")), False

    def _update_track_progress(self, dt: float) -> None:
        """Advance the car's arc-length position and record the metres gained."""
        state = self.vehicle.state
        reach = 2.0 * state.speed * dt + 0.5  # further is a projection jump
        s, _ = self._geometry.project(
            state.position, near=self._track_s, window=max(30.0, reach)
        )
        delta = float(self._geometry.difference(s, self._track_s))
        self._progress_delta = max(-reach, min(reach, delta))
        self._track_s = s

    def _get_observation(self) -> np.ndarray:
        """Build the observation vector matching the declared space."""
        mode = self.train_config.observation_mode
        if mode is ObservationMode.VECTOR:
            observation = self._get_vector_observation()
        elif mode is ObservationMode.SENSOR:
            observation = self._get_sensor_observation()
        else:  # COMBINED
            observation = np.concatenate(
                [self._get_vector_observation(), self._get_sensor_observation()]
            )

        observation = np.asarray(observation, dtype=np.float32)
        expected_shape = self.observation_space.shape
        if observation.shape != expected_shape:
            raise RuntimeError(
                f"{mode.value} observation shape {observation.shape} does not "
                f"match declared space {expected_shape}"
            )
        # Never leak NaN/Inf into agents; normalize to bounded sentinels.
        return np.nan_to_num(observation, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)

    def _get_vector_observation(self) -> np.ndarray:
        """
        Build the 80-float vector observation.

        Layout (see :func:`vector_observation_layout`): 14 vehicle-state
        features, 3 next-checkpoint features, 4 racing-line features, 3
        progress features, 9 always-zero opponent slots, 47 zeros of
        padding.  Speeds are normalized by 100 m/s (50 for lateral),
        angular velocity by 10 rad/s, distances by 200 m (checkpoint) or
        50 m (racing line).
        """
        state = self.vehicle.state
        obs: list[float] = []

        # Vehicle state (14)
        obs.extend(
            [
                state.speed / 100.0,
                state.forward_speed / 100.0,
                state.lateral_speed / 50.0,
                state.angular_velocity / 10.0,
                state.slip_angle,
                float(state.is_drifting),
                state.drift_intensity,
                float(state.on_road),
                state.surface_grip,
                state.throttle,
                state.brake,
                state.steering,
                float(state.boost_active),
                float(state.boost_cooldown_timer <= 0.0),
            ]
        )

        # Next checkpoint (3)
        next_cp = self.track.checkpoints[
            (self.last_checkpoint + 1) % len(self.track.checkpoints)
        ]
        to_cp = vec2_sub(next_cp.position, state.position)
        dist_to_cp = vec2_length(to_cp)
        dir_to_cp = vec2_normalize(to_cp) if dist_to_cp > 0 else vec2(0.0, 0.0)
        forward = vec2(np.cos(state.angle), np.sin(state.angle))
        obs.extend(
            [
                dist_to_cp / 200.0,
                vec2_dot(dir_to_cp, forward),
                vec2_dot(dir_to_cp, vec2(-forward[1], forward[0])),
            ]
        )

        # Racing line reference (4)
        legacy = self.train_config.observation_version == "legacy"
        num_checkpoints = max(len(self.track.checkpoints), 1)
        if legacy:
            obs.extend(self._legacy_racing_line_features(forward))
        else:
            obs.extend(self._racing_line_features(forward))

        # Progress (3)
        crossed = self.checkpoints_crossed
        if not legacy:
            crossed %= num_checkpoints  # fraction of the current lap
        obs.extend(
            [
                self.laps_completed / max(self.track.num_laps, 1),
                crossed / num_checkpoints,
                self.current_step / self.train_config.max_episode_steps,
            ]
        )

        # Opponent slots (9) — always zero in the single-agent environment.
        obs.extend([0.0] * 9)

        obs_array = np.array(obs, dtype=np.float32)
        if len(obs_array) < VECTOR_OBSERVATION_SIZE:
            obs_array = np.pad(obs_array, (0, VECTOR_OBSERVATION_SIZE - len(obs_array)))
        elif len(obs_array) > VECTOR_OBSERVATION_SIZE:
            obs_array = obs_array[:VECTOR_OBSERVATION_SIZE]
        return obs_array

    def _legacy_racing_line_features(self, forward: Vec2) -> list[float]:
        state = self.vehicle.state
        progress = (self.checkpoints_crossed % max(len(self.track.checkpoints), 1)) / max(
            len(self.track.checkpoints), 1
        )
        rl_point = self.track.get_racing_line_point(progress)
        to_rl = vec2_sub(rl_point.position, state.position)
        dist_rl = vec2_length(to_rl)
        return [
            dist_rl / 50.0,
            vec2_dot(vec2_normalize(to_rl) if dist_rl > 0 else vec2(0.0, 0.0), forward),
            rl_point.target_speed / 100.0,
            rl_point.curvature * 50.0,
        ]

    def _racing_line_features(self, forward: Vec2) -> list[float]:
        state = self.vehicle.state
        config = self.vehicle.config
        geometry = self._geometry
        s_ahead = self._track_s + 8.0 + 0.6 * state.speed
        to_point = vec2_sub(geometry.racing_point_at(s_ahead), state.position)
        distance = vec2_length(to_point)
        direction = vec2_normalize(to_point) if distance > 0 else vec2(0.0, 0.0)
        grip = config.grip * config.surface_grip_modifiers.get(self.track.theme, 1.0)
        speed_limit = geometry.speed_limit(
            self._track_s,
            lateral_accel=0.9 * config.tire_mu * config.peak_lateral_force * grip * GRAVITY,
            decel=0.5 * config.brake_force,
            top_speed=config.top_speed,
        )
        return [
            distance / 50.0,
            vec2_dot(direction, vec2(-forward[1], forward[0])),
            speed_limit / 100.0,
            geometry.curvature_at(s_ahead) * 50.0,
        ]

    def _get_sensor_observation(self) -> np.ndarray:
        """
        Build the raycast sensor observation.

        Rays originate at the vehicle centre, fanned around the heading by
        ``sensor_config['angles']`` (or evenly spaced when ``None``).
        Each reading is the hit distance divided by ``max_distance``
        (``1.0`` = no obstacle within range), followed by 6 vehicle-state
        values: speed/100, forward_speed/100, lateral_speed/50,
        angular_velocity/10, slip_angle, on_road flag.
        """
        sensor_cfg = self.train_config.sensor_config
        num_rays = int(sensor_cfg.get("num_rays", 16))
        max_dist = float(sensor_cfg.get("max_distance", 50.0))
        angles = sensor_cfg.get("angles")
        if angles is None:
            angles = np.linspace(-np.pi, np.pi, num_rays, endpoint=False).tolist()
        else:
            angles = list(angles)

        state = self.vehicle.state
        readings = [1.0] * len(angles)
        # The car itself is usually the only body, so most rays have no target.
        if len(self.physics_world.bodies) + len(self.physics_world.static_bodies) > 1:
            for i, angle_offset in enumerate(angles):
                ray_angle = state.angle + float(angle_offset)
                direction = vec2(np.cos(ray_angle), np.sin(ray_angle))
                hit, dist, _, _ = self.physics_world.raycast(
                    state.position, direction, max_dist, ignore_body=self.vehicle_body.id
                )
                readings[i] = dist / max_dist if hit else 1.0

        if self.train_config.observation_version != "legacy":
            edges = self._geometry.ray_distances(
                state.position, state.angle + np.asarray(angles, np.float64), max_dist
            )
            readings = np.minimum(readings, edges / max_dist)

        vehicle_state = np.array(
            [
                state.speed / 100.0,
                state.forward_speed / 100.0,
                state.lateral_speed / 50.0,
                state.angular_velocity / 10.0,
                state.slip_angle,
                float(state.on_road),
            ],
            dtype=np.float32,
        )
        return np.concatenate([np.array(readings, dtype=np.float32), vehicle_state])

    def _calculate_reward(self) -> float:
        """
        Compute the reward for the most recent step.

        Components (all coefficients from ``config.rewards``):

        * ``progress_per_meter`` × metres gained along the track (only while on
          the road; metres lost always count).
        * ``speed_bonus_factor`` × forward speed × dt when above 5 m/s, on
          the road and gaining ground.
        * ``checkpoint_bonus`` per forward gate crossing; ``lap_bonus``
          when the start/finish gate closes a lap.
        * ``collision_penalty`` × contacts recorded this step (charged
          once, then the per-step counter resets).
        * ``offroad_penalty_per_second`` × dt while off-road.
        * ``backward_penalty`` × dt while driving backwards.
        * ``spin_penalty`` × dt while drifting.
        * ``idle_penalty`` × dt after more than 1 s below
          ``termination['min_speed_threshold']``.
        * ``wrong_way_penalty`` × dt after more than 1 s moving against the
          track direction.

        With ``reward_version="legacy"`` progress is the distance travelled
        while moving forward (``backward_penalty`` × distance otherwise), the
        speed bonus is paid per step, and wrong-way means heading away from
        the next checkpoint.

        The result is always finite.
        """
        r = self.train_config.rewards
        legacy = self.train_config.reward_version == "legacy"
        reward = 0.0
        state = self.vehicle.state
        previous_position = self.last_position.copy()
        self.last_position = state.position.copy()

        # Progress and speed bonus
        if legacy:
            progress = vec2_length(vec2_sub(state.position, previous_position))
            if state.forward_speed > 0:
                reward += r["progress_per_meter"] * progress
            else:
                reward += r["backward_penalty"] * progress
            if state.forward_speed > 5.0:
                reward += r["speed_bonus_factor"] * state.forward_speed
        else:
            gained = self._progress_delta
            # Distance along the track only pays on the road; losses always count.
            if state.on_road or gained < 0:
                reward += r["progress_per_meter"] * gained
            if state.on_road and gained > 0 and state.forward_speed > 5.0:
                reward += r["speed_bonus_factor"] * state.forward_speed * self.sim_context.dt

        # Checkpoint crossing (forward-only; see Checkpoint.crossed_by)
        next_cp_idx = (self.last_checkpoint + 1) % len(self.track.checkpoints)
        next_cp = self.track.checkpoints[next_cp_idx]
        if next_cp.crossed_by(previous_position, state.position):
            if next_cp_idx == 0 and self.checkpoints_crossed > 0:
                self.laps_completed += 1
                self.lap_times.append(self.current_lap_time)
                if self.current_lap_time < self.best_lap_time:
                    self.best_lap_time = self.current_lap_time
                reward += r["lap_bonus"]
                self.current_lap_time = 0.0
            else:
                reward += r["checkpoint_bonus"]
            self.last_checkpoint = next_cp_idx
            self.checkpoints_crossed += 1

        # Collision penalty (charged once per contacting step)
        if self.step_collisions > 0:
            reward += r["collision_penalty"] * self.step_collisions

        # Off-road
        if not state.on_road:
            reward += r["offroad_penalty_per_second"] * self.sim_context.dt
            self.offroad_time += self.sim_context.dt
            self.total_offroad_time += self.sim_context.dt
        else:
            self.offroad_time = 0.0

        # Driving backwards
        if state.forward_speed < -1.0:
            reward += r["backward_penalty"] * self.sim_context.dt

        # Spinning
        if state.is_drifting:
            reward += r["spin_penalty"] * self.sim_context.dt

        # Idling
        if state.speed < self.train_config.termination["min_speed_threshold"]:
            self.idle_time += self.sim_context.dt
            if self.idle_time > 1.0:
                reward += r["idle_penalty"] * self.sim_context.dt
        else:
            self.idle_time = 0.0

        # Wrong way
        checkpoints = self.track.checkpoints
        if checkpoints:
            if legacy:  # heading away from the next gate
                next_gate = checkpoints[(self.last_checkpoint + 1) % len(checkpoints)]
                to_next = vec2_sub(next_gate.position, state.position)
                forward = vec2(np.cos(state.angle), np.sin(state.angle))
                wrong_way = vec2_dot(to_next, forward) < -0.5
            else:  # moving against the track direction
                tangent = self._geometry.tangent_at(self._track_s)
                wrong_way = vec2_dot(self.vehicle_body.velocity, tangent) < -WRONG_WAY_SPEED
            if wrong_way:
                self.wrong_way_time += self.sim_context.dt
                if self.wrong_way_time > 1.0:
                    reward += r["wrong_way_penalty"] * self.sim_context.dt
            else:
                self.wrong_way_time = 0.0

        if not math.isfinite(reward):
            # Should be unreachable; guarantees the Gymnasium contract.
            return 0.0
        return float(reward)

    def _check_termination(self) -> tuple[bool, bool, str | None]:
        """
        Evaluate episode-ending conditions.

        Natural termination (``terminated=True``): all laps completed,
        off-road longer than ``max_offroad_time``, more than
        ``max_collisions`` contacts, idling longer than ``max_idle_time``,
        or driving wrong-way longer than ``max_wrong_way_time``.
        Termination conditions are evaluated before truncation, so they
        win when both fire on the same step.

        Truncation (``truncated=True``): ``max_episode_steps`` reached or
        simulated time reached ``max_race_time``.

        Returns
        -------
        (terminated, truncated, reason)
            ``reason`` names the triggering condition (or is ``None``)
            and is surfaced as ``info["termination_reason"]`` /
            ``info["truncation_reason"]``.
        """
        t = self.train_config.termination

        if self.laps_completed >= self.track.num_laps:
            return True, False, "laps_completed"
        if self.offroad_time > t["max_offroad_time"]:
            return True, False, "max_offroad_time"
        if self.total_collisions >= t["max_collisions"]:
            return True, False, "max_collisions"
        if self.idle_time > t["max_idle_time"]:
            return True, False, "max_idle_time"
        if self.wrong_way_time > t["max_wrong_way_time"]:
            return True, False, "max_wrong_way_time"

        if self.current_step + 1 >= self.train_config.max_episode_steps:
            return False, True, "max_episode_steps"
        if self.sim_context.time + self.sim_context.dt >= self.train_config.max_race_time:
            return False, True, "max_race_time"
        return False, False, None

    def _get_info(self) -> dict[str, Any]:
        """Build the ``info`` dictionary for the current step."""
        state = self.vehicle.state
        return {
            "step": self.current_step,
            "time": self.sim_context.time,
            "position": state.position.copy(),
            "angle": state.angle,
            "speed": state.speed,
            "lap": self.laps_completed,
            "checkpoint": self.last_checkpoint,
            "checkpoints_crossed": self.checkpoints_crossed,
            "laps_completed": self.laps_completed,
            "best_lap_time": (
                self.best_lap_time if self.best_lap_time != float("inf") else 0.0
            ),
            "current_lap_time": self.current_lap_time,
            "lap_times": self.lap_times.copy(),
            "collision_count": self.total_collisions,
            "offroad_time": self.offroad_time,
            "total_offroad_time": self.total_offroad_time,
            "reward": self.episode_reward,
            "seed": self.sim_context.seed,
            "race_time": self.sim_context.time,
            "track_length": self.track.total_length,
            "on_road": state.on_road,
            "is_drifting": state.is_drifting,
            "track_valid": bool(self.track.is_valid),
            "track_errors": list(self.track.validation_errors),
            "total_checkpoints": len(self.track.checkpoints),
            "next_checkpoint": (self.last_checkpoint + 1)
            % max(1, len(self.track.checkpoints)),
            "terminated": bool(self._episode_done and not self._episode_truncated),
            "truncated": bool(self._episode_truncated),
            "action_mode": self.train_config.action_mode.value,
            "observation_mode": self.train_config.observation_mode.value,
            "dynamics": self.train_config.dynamics,
            **(
                {"termination_reason": self._end_reason}
                if self._episode_done and not self._episode_truncated
                else {}
            ),
            **(
                {"truncation_reason": self._end_reason}
                if self._episode_truncated
                else {}
            ),
        }

    def _log_telemetry(self, action: Any, reward: float) -> None:
        """Append one telemetry frame to the in-memory buffer."""
        self.telemetry_buffer.append(
            {
                "step": self.current_step,
                "time": self.sim_context.time,
                "position": self.vehicle.state.position.tolist(),
                "angle": self.vehicle.state.angle,
                "speed": self.vehicle.state.speed,
                "action": np.asarray(action).tolist(),
                "reward": reward,
                "total_reward": self.episode_reward,
                "lap": self.laps_completed,
                "checkpoint": self.last_checkpoint,
            }
        )

    # ------------------------------------------------------------------
    # Curriculum / telemetry accessors
    # ------------------------------------------------------------------
    def get_telemetry(self) -> list[dict[str, Any]]:
        """Return a copy of the telemetry frames recorded this episode."""
        return [dict(frame) for frame in self.telemetry_buffer]

    def set_curriculum_stage(self, stage: int) -> None:
        """Clamp and set the curriculum stage used on the next reset."""
        max_stage = len(self.train_config.curriculum.get("stages", [])) - 1
        self.curriculum_stage = max(0, min(int(stage), max_stage))

    def advance_curriculum(self) -> bool:
        """Advance to the next curriculum stage; ``True`` if advanced."""
        max_stage = len(self.train_config.curriculum.get("stages", [])) - 1
        if self.curriculum_stage < max_stage:
            self.curriculum_stage += 1
            return True
        return False

    # ------------------------------------------------------------------
    # Rendering / cleanup
    # ------------------------------------------------------------------
    def render(self) -> np.ndarray | None:
        """
        Draw the live top-down training viewer.

        ``human`` mode opens/updates a pygame window and returns ``None``;
        ``rgb_array`` returns an ``H x W x 3`` uint8 frame.  Returns
        ``None`` when no episode has been started yet or when rendering
        was not requested.  Closing the window (human mode) stops further
        rendering until the environment is reset.
        """
        if self.render_mode not in ("human", "rgb_array") or self.track is None:
            return None

        import pygame

        width, height = 1000, 720
        if not pygame.get_init():
            pygame.init()

        if self.render_mode == "human":
            if not pygame.display.get_init():
                pygame.display.init()
            if self._render_surface is None:
                self._render_surface = pygame.display.set_mode((width, height))
                pygame.display.set_caption("City Drive | RL Training Viewer")
            surface = self._render_surface
        else:
            surface = pygame.Surface((width, height))

        surface.fill((23, 31, 40))
        points = self.track.centerline
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span_x = max(max_x - min_x, 1.0)
        span_y = max(max_y - min_y, 1.0)
        hud_height = 142
        padding = 40
        scale = min(
            (width - 2 * padding) / span_x, (height - hud_height - 2 * padding) / span_y
        )
        x_offset = (width - span_x * scale) * 0.5
        y_offset = hud_height + (height - hud_height - span_y * scale) * 0.5

        def screen_point(point: Vec2) -> tuple[int, int]:
            # World y points down the screen, as in the game window, so
            # positive steering turns right in both views.
            return (
                int(x_offset + (float(point[0]) - min_x) * scale),
                int(y_offset + (float(point[1]) - min_y) * scale),
            )

        # Fill the road between its boundaries so it is drawn at its true width.
        left = [screen_point(p) for p in self.track.left_boundary]
        right = [screen_point(p) for p in self.track.right_boundary]
        for i in range(min(len(left), len(right)) - 1):
            pygame.draw.polygon(
                surface, (65, 76, 87), [left[i], left[i + 1], right[i + 1], right[i]]
            )
        for edge in (left, right):
            if len(edge) >= 2:
                pygame.draw.lines(surface, (9, 13, 18), False, edge, 3)
        path_points = [screen_point(p) for p in points]
        if len(path_points) >= 2:
            pygame.draw.lines(surface, (120, 132, 142), False, path_points, 1)

        for checkpoint in self.track.checkpoints:
            left_end, right_end = checkpoint.get_bounds()
            color = (245, 194, 66) if checkpoint.is_start_finish else (68, 191, 175)
            pygame.draw.line(surface, color, screen_point(left_end), screen_point(right_end), 2)

        state = self.vehicle.state if self.vehicle is not None else None
        if state is not None:
            position = np.asarray(state.position, dtype=float)
            forward = np.array([np.cos(state.angle), np.sin(state.angle)])
            side = np.array([-forward[1], forward[0]])
            size = max(1.0, 14.0 / (5.0 * scale))  # at least 14 px long
            nose = position + forward * 3.0 * size
            rear = position - forward * 2.0 * size
            car_points = [
                screen_point(nose),
                screen_point(rear + side * 1.15 * size),
                screen_point(rear - side * 1.15 * size),
            ]
            pygame.draw.polygon(surface, (77, 170, 255), car_points)
            pygame.draw.polygon(surface, (225, 242, 255), car_points, 2)

        if self._render_font is None:
            self._render_font = pygame.font.Font(None, 25)
            self._render_small_font = pygame.font.Font(None, 20)

        speed = state.speed * 3.6 if state is not None else 0.0
        hud_lines = [
            ("CITY DRIVE  /  REINFORCEMENT LEARNING", (235, 243, 250)),
            (
                f"Seed: {self.track.seed}    Map: {'VALID' if self.track.is_valid else 'INVALID'}",
                (113, 230, 185) if self.track.is_valid else (255, 110, 110),
            ),
            (
                f"Episode step: {self.current_step}    Speed: {speed:.1f} km/h",
                (215, 225, 235),
            ),
            (
                f"Reward: {self.episode_reward:.2f}    Checkpoints: {self.checkpoints_crossed}",
                (215, 225, 235),
            ),
            (
                f"Laps completed: {self.laps_completed}/{self.track.num_laps}",
                (215, 225, 235),
            ),
            (
                "Blue arrow = learning agent     Gold = start/finish     Teal = checkpoint",
                (156, 174, 190),
            ),
        ]
        pygame.draw.rect(surface, (14, 21, 29), (0, 0, width, hud_height))
        for i, (label, color) in enumerate(hud_lines):
            font = self._render_font if i == 0 else self._render_small_font
            surface.blit(font.render(label, True, color), (20, 14 + i * 21))

        if self.render_mode == "human":
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.display.quit()
                    self._render_surface = None
                    self.render_mode = None
                    return None
            pygame.display.flip()
            if self._render_clock is None:
                self._render_clock = pygame.time.Clock()
            self._render_clock.tick(60)
            return None

        pixels = pygame.surfarray.array3d(surface)
        return np.transpose(pixels, (1, 0, 2)).copy()

    def close(self) -> None:
        """Release viewer resources.  Safe to call repeatedly."""
        if self._render_surface is not None:
            try:
                import pygame

                if pygame.display.get_init():
                    pygame.display.quit()
            finally:
                self._render_surface = None
                self._render_clock = None
                self._render_font = None
                self._render_small_font = None


def make_racing_env(
    config: TrainingConfig | None = None,
    game_config: Config | None = None,
    render_mode: str | None = None,
) -> RacingEnv:
    """
    Factory that constructs a :class:`RacingEnv`.

    Equivalent to ``RacingEnv(config, game_config, render_mode)``; provided
    for discoverable direct construction without ``gym.make``.

    Example
    -------
    >>> from city_drive_rl import TrainingConfig, make_racing_env
    >>> env = make_racing_env(TrainingConfig(action_mode="discrete"))
    >>> obs, info = env.reset(seed=7)  # doctest: +SKIP
    >>> env.close()  # doctest: +SKIP
    """
    return RacingEnv(config=config, game_config=game_config, render_mode=render_mode)
