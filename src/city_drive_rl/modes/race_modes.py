"""
Race modes: the interactive game shell's selectable modes.

* :class:`OneVOneMode` — player versus one scripted opponent.
* :class:`OneVFourMode` — player versus four scripted opponents.
* :class:`AIVsAIMode` — pure AI benchmark race.
* :class:`TrainingViewerMode` — drives a :class:`~city_drive_rl.ai.training_env.RacingEnv`
  inside the game shell (single-agent training viewer).

All modes share :class:`BaseRaceMode`, which owns the simulation loop:
countdown, input handling, physics stepping, race management and render
callbacks.  Modes work headless (no pygame required) as long as rendering
is never requested.

Races are time trials by default (:attr:`RaceModeConfig.time_trial`): all
cars share the track but never touch or react to each other, and each is
timed from the start to the finish.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from city_drive_rl.ai.npc_ai import NPCAI, AIProfile, create_npc_ai
from city_drive_rl.ai.training_env import (
    ActionMode,
    ObservationMode,
    RacingEnv,
    TrainingConfig,
)
from city_drive_rl.core.config import Config, SimulationContext
from city_drive_rl.core.math import Vec2, vec2
from city_drive_rl.core.physics import PhysicsWorld, RigidBody
from city_drive_rl.modes.race_system import (
    RaceConfig,
    RaceManager,
    RaceResult,
    RaceState,
)
from city_drive_rl.track.generator import TrackGenerator, TrackGeneratorConfig
from city_drive_rl.track.geometry import TrackGeometry
from city_drive_rl.track.track import Track
from city_drive_rl.vehicles.presets import get_vehicle_preset
from city_drive_rl.vehicles.vehicle import Vehicle, create_vehicle_body

__all__ = [
    "RaceMode",
    "RaceModeConfig",
    "BaseRaceMode",
    "OneVOneMode",
    "OneVFourMode",
    "AIVsAIMode",
    "TrainingViewerMode",
    "create_race_mode",
]


class RaceMode(Enum):
    """Selectable game modes."""

    TRAINING = "training"
    ONE_V_ONE = "1v1"
    ONE_V_FOUR = "1v4"


@dataclass
class RaceModeConfig:
    """
    Configuration for race modes.

    Attributes
    ----------
    mode:
        Which mode this config belongs to (set by the mode itself).
    seed:
        Default race seed (int or str); ``None`` draws one randomly.
    theme, complexity, road_width:
        Track generation parameters.
    num_laps:
        Laps required to finish.
    vehicle_preset:
        Opponent vehicle preset name.
    ai_profile:
        Opponent AI profile value (see
        :class:`~city_drive_rl.ai.npc_ai.AIProfile`).
    catchup_enabled, catchup_strength:
        Rubber-banding for trailing cars (ignored in a time trial).
    ghost_car:
        Record ghost telemetry for the player.
    player_vehicle_preset, player_is_human:
        Player vehicle and control source.
    time_trial:
        ``True`` (default): every car drives the same track on its own.
        Cars pass through each other, start from the same spot, get no
        per-car performance spread, ignore one another and are ranked by
        their time to the finish.  ``False``: wheel-to-wheel racing with
        contact, a staggered grid and opponents of slightly different pace.
    """

    mode: RaceMode
    seed: int | str | None = None
    theme: str = "asphalt"
    complexity: float | None = None
    road_width: float | None = None
    num_laps: int = 3
    vehicle_preset: str = "balanced"
    ai_profile: str = "normal"
    catchup_enabled: bool = False
    catchup_strength: float = 0.1
    ghost_car: bool = False
    player_vehicle_preset: str = "balanced"
    player_is_human: bool = True
    time_trial: bool = True


class BaseRaceMode:
    """
    Shared simulation loop for race modes.

    Lifecycle: ``initialize(seed)`` → repeated ``step(dt, player_input)``
    → ``get_result()`` once ``finished``.  ``pause()``/``resume()`` freeze
    the simulation; ``set_render_callback`` receives per-step render data.
    """

    def __init__(self, config: RaceModeConfig, game_config: Config) -> None:
        self.config = config
        self.game_config = game_config

        self.sim_context: SimulationContext | None = None
        self.physics_world: PhysicsWorld | None = None
        self.track: Track | None = None
        self.track_generator: TrackGenerator | None = None

        self.vehicles: list[Vehicle] = []
        self.vehicle_bodies: list[RigidBody] = []
        self.npc_ais: list[NPCAI] = []

        self.race_manager: RaceManager | None = None
        self._contacts: set[tuple[int, int]] = set()  # bodies touching last step
        self._geometry: tuple[Track, TrackGeometry] | None = None  # surface cache

        self.running = False
        self.paused = False
        self.finished = False

        self.render_callback: Callable[[dict[str, Any]], None] | None = None

    def initialize(self, seed: int | str | None = None) -> None:
        """
        Initialize the race: context, physics, track, vehicles and race
        manager.

        Raises
        ------
        RuntimeError
            If track generation fails validation for this seed.
        ValueError
            For an unknown theme or invalid seed.
        """
        race_seed = seed if seed is not None else self.config.seed
        if race_seed is None:
            race_seed = int(np.random.randint(0, 2**31 - 1))
        if isinstance(race_seed, (bool, np.bool_)) or not isinstance(
            race_seed, (int, np.integer, str)
        ):
            raise ValueError(
                f"Race seed must be an int or str, got {type(race_seed).__name__}."
            )
        if isinstance(race_seed, np.integer):
            race_seed = int(race_seed)

        self.sim_context = SimulationContext(self.game_config, race_seed)
        self.physics_world = PhysicsWorld(
            self.game_config,
            self.sim_context.get_rng("physics"),
            body_contacts=not self.config.time_trial,
        )
        self.vehicles, self.vehicle_bodies, self.npc_ais = [], [], []
        self._contacts = set()

        self.track_generator = TrackGenerator(TrackGeneratorConfig())
        complexity = self.config.complexity if self.config.complexity is not None else 0.5
        road_width = self.config.road_width
        if road_width is None:
            road_width = self.game_config.track.min_road_width
        self.track = self.track_generator.generate(
            seed=race_seed,
            theme=self.config.theme,
            complexity=complexity,
            road_width=road_width,
        )
        if not self.track.is_valid:
            raise RuntimeError(
                f"Seed {race_seed!r} generated an invalid track: "
                + "; ".join(self.track.validation_errors)
            )

        self._create_vehicles()

        race_config = RaceConfig(
            num_laps=self.config.num_laps,
            num_opponents=max(0, len(self.vehicles) - 1),
            seed=race_seed,
            theme=self.config.theme,
            vehicle_preset=self.config.vehicle_preset,
            ai_profile=self.config.ai_profile,
            catchup_enabled=self.config.catchup_enabled and not self.config.time_trial,
            catchup_strength=self.config.catchup_strength,
            ghost_car=self.config.ghost_car,
        )
        participant_infos = []
        for i, vehicle in enumerate(self.vehicles):
            participant_infos.append(
                {
                    "name": vehicle.state.name or f"Car {i + 1}",
                    "is_player": i == 0 and self.config.player_is_human,
                    "vehicle_id": vehicle.body.id,
                }
            )
        self.race_manager = RaceManager(
            race_config, self.track, self.physics_world, self.vehicles, participant_infos
        )
        self.race_manager.race_state = RaceState.COUNTDOWN
        self.running = True
        self.paused = False
        self.finished = False

    def _create_vehicles(self) -> None:
        """Create the vehicles for this mode.  Override in subclasses."""
        raise NotImplementedError

    def _spawn(self, vehicle: Vehicle, slot: int) -> None:
        """Put ``vehicle`` on grid ``slot``; a time trial starts every car alike."""
        assert self.track is not None
        position, angle = self.track.get_spawn_position(0 if self.config.time_trial else slot)
        vehicle.reset(position, angle)

    def _pace(self, offset: float) -> float:
        """Opponent performance multiplier; identical cars in a time trial."""
        return 1.0 if self.config.time_trial else 1.0 + offset

    def step(
        self, dt: float, player_input: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """
        Advance the race by one fixed step.

        Input handling: during the countdown all driver inputs are locked
        to zero; afterwards the player input (or stored keyboard state) and
        the scripted NPC decisions are applied, forces are accumulated,
        physics integrates for ``dt``, vehicle states sync, collisions are
        counted and the race manager updates laps/positions.

        Returns the state dictionary from :meth:`_get_state`.
        """
        if not self.running or self.paused or self.sim_context is None:
            return self._get_state()

        sim_time = self.sim_context.time

        # Countdown / race start
        racing = False
        if self.race_manager is not None:
            if self.race_manager.race_state == RaceState.COUNTDOWN:
                started, _countdown = self.race_manager.update_countdown(dt)
                if started:
                    self.race_manager.start_race(sim_time)
            racing = self.race_manager.race_state == RaceState.RACING

        if racing:
            if player_input and self.config.player_is_human:
                self.vehicles[0].set_input(
                    float(player_input.get("throttle", 0.0)),
                    float(player_input.get("brake", 0.0)),
                    float(player_input.get("steering", 0.0)),
                    bool(player_input.get("boost", False)),
                )
            # In a time trial each car drives as if it were alone.
            traffic = [] if self.config.time_trial else self.vehicles
            for npc_ai in self.npc_ais:
                decision = npc_ai.update(dt, traffic)
                npc_ai.vehicle.set_input(
                    decision.throttle,
                    decision.brake,
                    decision.steering,
                    decision.boost,
                    reverse=decision.reverse,
                )
        else:
            # Inputs stay locked until the lights go out.
            for vehicle in self.vehicles:
                vehicle.set_input(0.0, 0.0, 0.0, False)

        # Accumulate forces from the current state, then integrate.
        for vehicle in self.vehicles:
            vehicle.apply_forces(dt)
        collisions = self.physics_world.step(dt)

        # Sync vehicle states and count contacts per vehicle.
        for vehicle in self.vehicles:
            surface_type, on_road = self._get_surface_at_position(vehicle.state.position)
            vehicle.step(dt, surface_type, on_road)
        # A collision is counted when two bodies start touching, not once per
        # physics substep while they stay in contact.
        contacts = {(col.body_a, col.body_b) for col in collisions}
        for pair in contacts - self._contacts:
            for vehicle in self.vehicles:
                if vehicle.body.id in pair:
                    vehicle.state.collision_count += 1
        self._contacts = contacts

        if self.race_manager is not None:
            self.race_manager.update(dt, sim_time)

        self.sim_context.advance_step()

        if self.race_manager is not None and self.race_manager.race_state == RaceState.FINISHED:
            self.finished = True
            self.running = False

        if self.render_callback is not None:
            self.render_callback(self._get_render_data())

        return self._get_state()

    def _get_surface_at_position(self, position: Vec2) -> tuple[str, bool]:
        """
        Surface name and on-road flag at ``position``.

        Returns the track theme within half the road width (10% tolerance)
        and the theme's ``*_offroad`` surface outside it.
        """
        if self.track is None or len(self.track.centerline) < 3:
            return "asphalt", True

        if self._geometry is None or self._geometry[0] is not self.track:
            self._geometry = (self.track, TrackGeometry(self.track))
        min_dist = self._geometry[1].distance(position)
        half_width = self.track.road_width * 0.5
        on_road = min_dist <= half_width * 1.1
        if on_road:
            return self.track.theme, True
        return (
            str(self.track.theme_data.get("offroad_surface", f"{self.track.theme}_offroad")),
            False,
        )

    def _get_state(self) -> dict[str, Any]:
        """Current race state for UI/telemetry (see docs for the schema)."""
        state: dict[str, Any] = {
            "running": self.running,
            "paused": self.paused,
            "finished": self.finished,
            "race_state": self.race_manager.race_state.value if self.race_manager else "uninitialized",
            "countdown": self.race_manager.current_countdown if self.race_manager else 0,
            "sim_time": self.sim_context.time if self.sim_context else 0,
            "seed": self.sim_context.seed if self.sim_context else None,
            "track": self.track.to_dict() if self.track else None,
            "participants": [],
        }
        if self.race_manager:
            for p in self.race_manager.participants:
                vehicle = next((v for v in self.vehicles if v.body.id == p.vehicle_id), None)
                v_state = vehicle.state if vehicle else None
                state["participants"].append(
                    {
                        "id": p.id,
                        "name": p.name,
                        "position": p.position,
                        "state": p.state.value,
                        "lap": p.current_lap,
                        "total_laps": p.total_laps,
                        "checkpoint": p.last_checkpoint,
                        "race_time": p.race_time,
                        "current_lap_time": p.current_lap_time,
                        "best_lap_time": (
                            p.best_lap_time if p.best_lap_time != float("inf") else 0
                        ),
                        "lap_times": [lt.time for lt in p.lap_times],
                        "speed": v_state.speed if v_state else 0,
                        "max_speed": p.max_speed,
                        "collisions": p.collisions,
                        "offroad_time": p.offroad_time,
                        "is_player": p.is_player,
                    }
                )
        return state

    def _get_render_data(self) -> dict[str, Any]:
        """Data passed to the render callback each step."""
        return {
            "track": self.track,
            "vehicles": self.vehicles,
            "race_state": self._get_state(),
            "camera_target": self.vehicles[0].state.position if self.vehicles else vec2(0, 0),
        }

    def set_render_callback(self, callback: Callable[[dict[str, Any]], None] | None) -> None:
        """Set (or clear with ``None``) the per-step render callback."""
        self.render_callback = callback

    def pause(self) -> None:
        """Freeze the simulation."""
        self.paused = True
        if self.race_manager and self.race_manager.race_state == RaceState.RACING:
            self.race_manager.race_state = RaceState.PAUSED

    def resume(self) -> None:
        """Unfreeze the simulation."""
        self.paused = False
        if self.race_manager and self.race_manager.race_state == RaceState.PAUSED:
            self.race_manager.race_state = RaceState.RACING

    def get_result(self) -> RaceResult | None:
        """Final race result, or ``None`` while the race is unfinished."""
        if self.race_manager and self.finished:
            return self.race_manager.get_race_result()
        return None

    def set_player_input(
        self, throttle: float, brake: float, steering: float, boost: bool = False
    ) -> None:
        """Set player controls directly (only when the player is human)."""
        if self.vehicles and self.config.player_is_human:
            self.vehicles[0].set_input(throttle, brake, steering, boost)


class OneVOneMode(BaseRaceMode):
    """Player versus one scripted opponent."""

    def __init__(self, config: RaceModeConfig, game_config: Config) -> None:
        super().__init__(config, game_config)
        self.config.mode = RaceMode.ONE_V_ONE

    def _create_vehicles(self) -> None:
        assert self.sim_context is not None and self.physics_world is not None
        assert self.track is not None

        player_rng = self.sim_context.get_rng("player")
        player_config = get_vehicle_preset(self.config.player_vehicle_preset)
        player_body = create_vehicle_body(player_config)
        self.physics_world.add_body(player_body)
        player_vehicle = Vehicle(player_config, player_body, player_rng)
        player_vehicle.state.name = "Player"
        self._spawn(player_vehicle, 0)
        self.vehicles.append(player_vehicle)
        self.vehicle_bodies.append(player_body)

        opp_rng = self.sim_context.get_rng("opponent_0")
        opp_config = get_vehicle_preset(self.config.vehicle_preset)
        opp_body = create_vehicle_body(opp_config)
        self.physics_world.add_body(opp_body)
        opp_vehicle = Vehicle(opp_config, opp_body, opp_rng)
        opp_vehicle.state.name = "Opponent"
        self._spawn(opp_vehicle, 1)
        self.vehicles.append(opp_vehicle)
        self.vehicle_bodies.append(opp_body)

        try:
            ai_profile = AIProfile(self.config.ai_profile)
        except ValueError:
            ai_profile = AIProfile.NORMAL
        self.npc_ais.append(
            create_npc_ai(opp_vehicle, self.track, ai_profile, opp_rng, self.physics_world)
        )


class OneVFourMode(BaseRaceMode):
    """Player versus four scripted opponents with varied AI profiles."""

    def __init__(self, config: RaceModeConfig, game_config: Config) -> None:
        super().__init__(config, game_config)
        self.config.mode = RaceMode.ONE_V_FOUR

    def _create_vehicles(self) -> None:
        assert self.sim_context is not None and self.physics_world is not None
        assert self.track is not None

        player_rng = self.sim_context.get_rng("player")
        player_config = get_vehicle_preset(self.config.player_vehicle_preset)
        player_body = create_vehicle_body(player_config)
        self.physics_world.add_body(player_body)
        player_vehicle = Vehicle(player_config, player_body, player_rng)
        player_vehicle.state.name = "Player"
        self._spawn(player_vehicle, 0)
        self.vehicles.append(player_vehicle)
        self.vehicle_bodies.append(player_body)

        profiles = [
            AIProfile.NORMAL,
            AIProfile.EXPERT,
            AIProfile.AGGRESSIVE,
            AIProfile.DEFENSIVE,
        ]
        for i in range(4):
            opp_rng = self.sim_context.get_rng(f"opponent_{i}")
            opp_config = get_vehicle_preset(self.config.vehicle_preset)
            variation = self._pace((i - 1.5) * 0.05)  # -7.5% .. +7.5%
            opp_config.top_speed *= variation
            opp_config.acceleration *= variation
            opp_body = create_vehicle_body(opp_config)
            self.physics_world.add_body(opp_body)
            opp_vehicle = Vehicle(opp_config, opp_body, opp_rng)
            opp_vehicle.state.name = f"Opponent {i + 1}"
            self._spawn(opp_vehicle, i + 1)
            self.vehicles.append(opp_vehicle)
            self.vehicle_bodies.append(opp_body)

            ai_profile = profiles[i % len(profiles)]
            self.npc_ais.append(
                create_npc_ai(opp_vehicle, self.track, ai_profile, opp_rng, self.physics_world)
            )


class AIVsAIMode(BaseRaceMode):
    """Pure AI race (no human player) for benchmarking scripted driving."""

    def __init__(self, config: RaceModeConfig, game_config: Config, num_ai: int = 5) -> None:
        super().__init__(config, game_config)
        if num_ai < 2:
            raise ValueError(f"num_ai must be >= 2, got {num_ai}")
        self.num_ai = num_ai
        self.config.player_is_human = False

    def _create_vehicles(self) -> None:
        assert self.sim_context is not None and self.physics_world is not None
        assert self.track is not None

        profiles = [
            AIProfile.BEGINNER,
            AIProfile.NORMAL,
            AIProfile.EXPERT,
            AIProfile.AGGRESSIVE,
            AIProfile.DEFENSIVE,
        ]
        for i in range(self.num_ai):
            veh_rng = self.sim_context.get_rng(f"ai_{i}")
            veh_config = get_vehicle_preset(self.config.vehicle_preset)
            variation = self._pace((i - (self.num_ai - 1) / 2) * 0.03)
            veh_config.top_speed *= variation
            veh_config.acceleration *= variation
            veh_body = create_vehicle_body(veh_config)
            self.physics_world.add_body(veh_body)
            vehicle = Vehicle(veh_config, veh_body, veh_rng)
            vehicle.state.name = f"AI {i + 1}"
            self._spawn(vehicle, i)
            self.vehicles.append(vehicle)
            self.vehicle_bodies.append(veh_body)

            ai_profile = profiles[i % len(profiles)]
            self.npc_ais.append(
                create_npc_ai(vehicle, self.track, ai_profile, veh_rng, self.physics_world)
            )


class TrainingViewerMode:
    """
    Single-agent training viewer for the game shell.

    Adapts a :class:`RacingEnv` to the race-mode interface so the
    interactive game can show the Gymnasium environment with its own HUD:
    the player drives the agent car with the keyboard, and finished
    episodes restart automatically on a fresh deterministic seed.

    The environment itself renders nothing here — the game shell's
    :class:`~city_drive_rl.ui.renderer.Renderer` draws the scene.
    """

    def __init__(self, config: RaceModeConfig, game_config: Config) -> None:
        self.config = config
        self.game_config = game_config
        self.env: RacingEnv | None = None
        self.sim_context: SimulationContext | None = None
        self.track: Track | None = None
        self.vehicles: list[Vehicle] = []
        self.race_manager = None  # no RaceManager in single-agent mode
        self.running = False
        self.paused = False
        self.finished = False
        self.render_callback: Callable[[dict[str, Any]], None] | None = None
        self.last_info: dict[str, Any] = {}
        self.episode_count = 0
        self._pending_input = (0.0, 0.0, 0.0, False)

    def initialize(self, seed: int | str | None = None) -> None:
        """Create the environment and start the first episode."""
        train_config = TrainingConfig(
            observation_mode=ObservationMode.VECTOR,
            action_mode=ActionMode.CONTINUOUS,
            track_theme=self.config.theme,
            track_complexity=self.config.complexity,
            road_width=self.config.road_width,
        )
        train_config.curriculum["enabled"] = False
        self.env = RacingEnv(config=train_config, game_config=self.game_config)
        episode_seed = seed if seed is not None else self.config.seed
        _, info = self.env.reset(seed=episode_seed)
        self.last_info = info
        self._sync_from_env()
        self.running = True
        self.paused = False
        self.finished = False

    def _sync_from_env(self) -> None:
        """Refresh the shell-facing attributes after (re)creation/reset."""
        assert self.env is not None
        self.sim_context = self.env.sim_context
        self.track = self.env.track
        self.vehicles = [self.env.vehicle]

    def set_player_input(
        self, throttle: float, brake: float, steering: float, boost: bool = False
    ) -> None:
        """Store the latest keyboard input as a continuous action."""
        self._pending_input = (float(throttle), float(brake), float(steering), bool(boost))

    def step(
        self, dt: float, player_input: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Advance one environment step using the stored/player input."""
        if not self.running or self.paused or self.env is None:
            return self._get_state()

        if player_input is not None:
            throttle = float(player_input.get("throttle", 0.0))
            brake = float(player_input.get("brake", 0.0))
            steering = float(player_input.get("steering", 0.0))
        else:
            throttle, brake, steering, _boost = self._pending_input

        action = np.array([steering, throttle, brake], dtype=np.float32)
        _, _, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            # Keep the viewer running: restart with a fresh deterministic draw.
            self.episode_count += 1
            _, info = self.env.reset()
            self._sync_from_env()
        self.last_info = info

        if self.render_callback is not None:
            self.render_callback(self._get_render_data())
        return self._get_state()

    def _get_state(self) -> dict[str, Any]:
        """State dict shaped like :meth:`BaseRaceMode._get_state` for the HUD."""
        info = self.last_info
        track = self.track
        state: dict[str, Any] = {
            "running": self.running,
            "paused": self.paused,
            "finished": False,
            "race_state": "paused" if self.paused else "racing",
            "countdown": 0,
            "sim_time": self.sim_context.time if self.sim_context else 0,
            "seed": info.get("seed"),
            "track": track.to_dict() if track else None,
            "participants": [],
        }
        if track is not None:
            state["participants"].append(
                {
                    "id": 0,
                    "name": "Agent",
                    "position": 1,
                    "state": "racing",
                    "lap": int(info.get("laps_completed", 0)),
                    "total_laps": int(track.num_laps),
                    "checkpoint": int(info.get("next_checkpoint", 0)),
                    "race_time": float(info.get("time", 0.0)),
                    "current_lap_time": float(info.get("current_lap_time", 0.0)),
                    "best_lap_time": float(info.get("best_lap_time", 0.0)),
                    "lap_times": list(info.get("lap_times", [])),
                    "speed": float(info.get("speed", 0.0)),
                    "max_speed": float(info.get("speed", 0.0)),
                    "collisions": int(info.get("collision_count", 0)),
                    "offroad_time": float(info.get("total_offroad_time", 0.0)),
                    "is_player": True,
                }
            )
        return state

    def _get_render_data(self) -> dict[str, Any]:
        return {
            "track": self.track,
            "vehicles": self.vehicles,
            "race_state": self._get_state(),
            "camera_target": self.vehicles[0].state.position if self.vehicles else vec2(0, 0),
        }

    def set_render_callback(self, callback: Callable[[dict[str, Any]], None] | None) -> None:
        """Set (or clear with ``None``) the per-step render callback."""
        self.render_callback = callback

    def pause(self) -> None:
        """Freeze the viewer."""
        self.paused = True

    def resume(self) -> None:
        """Unfreeze the viewer."""
        self.paused = False

    def get_result(self) -> None:
        """Episodes restart automatically; there is no final race result."""
        return None


def create_race_mode(
    mode: RaceMode, config: RaceModeConfig, game_config: Config
) -> BaseRaceMode | TrainingViewerMode:
    """
    Construct the mode object for ``mode``.

    Raises
    ------
    ValueError
        For unknown modes.
    """
    if mode is RaceMode.ONE_V_ONE:
        return OneVOneMode(config, game_config)
    if mode is RaceMode.ONE_V_FOUR:
        return OneVFourMode(config, game_config)
    if mode is RaceMode.TRAINING:
        return TrainingViewerMode(config, game_config)
    raise ValueError(f"Unknown race mode: {mode!r}")
