"""
Interactive game shell.

:class:`Game` owns the pygame window, menu stack, telemetry recording and
the fixed-timestep main loop, and delegates simulation to whichever
:class:`~city_drive_rl.modes.race_modes.BaseRaceMode` (or
:class:`~city_drive_rl.modes.race_modes.TrainingViewerMode`) is active.

Run it with ``python -m city_drive_rl.game`` (requires the ``render``
extra).  Headless operation (``Game(headless=True)``) steps the simulation
without creating a window, which is useful for smoke tests.

Keyboard controls while driving: arrows/WASD drive, Shift/Space boost (only
for vehicles with ``has_boost``), Esc pauses, F1/F2/F4/F5 toggle debug
overlays, ``+``/``-`` zoom.
"""

from __future__ import annotations

import sys
import traceback
from typing import Any

import pygame

from city_drive_rl.core.config import Config, load_config
from city_drive_rl.modes.race_modes import RaceMode, RaceModeConfig, create_race_mode
from city_drive_rl.telemetry.telemetry import TelemetryRecorder
from city_drive_rl.ui.menus import MenuManager
from city_drive_rl.ui.renderer import Renderer, create_renderer

__all__ = ["Game", "create_game"]


class Game:
    """
    Main game class.

    Manages configuration, renderer and menus, the active race mode,
    keyboard input, telemetry recording and the main loop.

    Parameters
    ----------
    config:
        Simulation configuration (see :func:`~city_drive_rl.core.config.load_config`).
    headless:
        When ``True`` no window is created and rendering is skipped; the
        simulation still steps.
    """

    def __init__(self, config: Config, headless: bool = False) -> None:
        self.config = config
        self.headless = headless
        self.running = True
        self.clock: pygame.time.Clock | None = None

        self.renderer: Renderer | None = None
        self.menu_manager: MenuManager | None = None

        self.current_mode: Any | None = None
        self.mode_type: RaceMode | None = None

        telemetry_cfg = (
            config.telemetry.to_dict() if hasattr(config.telemetry, "to_dict") else dict(config.telemetry)
        )
        # Relative telemetry/replay paths resolve against the working
        # directory, matching the shipped configuration (replays/, logs/).
        self.telemetry_recorder = TelemetryRecorder(telemetry_cfg, output_dir=".")

        self.selected_vehicle = "balanced"
        self.selected_seed: int | str | None = None
        self.selected_ai_profile = "normal"
        self.selected_mode = RaceMode.TRAINING

    def initialize(self) -> bool:
        """Initialize pygame, renderer and menus.  Returns success."""
        try:
            if not self.headless:
                pygame.init()
                pygame.display.set_caption("City Drive")
                self.renderer = create_renderer(self.config.to_dict())
                self.renderer.initialize()

                self.menu_manager = MenuManager(self.renderer, self.config.to_dict())
                self.menu_manager.on_mode_selected = self._on_mode_selected
                self.menu_manager.on_seed_entered_callback = self._on_seed_entered
                self.menu_manager.on_quit = self._on_quit
                self.menu_manager.on_restart = self._on_restart
                self.menu_manager.on_resume = self._on_resume
                self.clock = pygame.time.Clock()
            else:
                self.clock = None
            return True
        except Exception as exc:  # noqa: BLE001 - report and abort startup
            print(f"Failed to initialize game: {exc}")
            traceback.print_exc()
            return False

    # ------------------------------------------------------------------
    # Menu callbacks
    # ------------------------------------------------------------------
    def _on_mode_selected(self, mode: RaceMode) -> None:
        """Handle mode selection from the menu."""
        self.selected_mode = mode
        if self.menu_manager is not None:
            self.menu_manager.seed_menu.input_active = True

    def _on_seed_entered(self, seed: str) -> None:
        """Handle seed entry: remember it and start the episode."""
        self.selected_seed = seed
        self._start_race()

    def _on_quit(self) -> None:
        """Handle quit."""
        self.running = False

    def _on_restart(self) -> None:
        """Restart the current mode with the same seed."""
        self._start_race()

    def _on_resume(self) -> None:
        """Resume from pause."""
        if self.current_mode:
            self.current_mode.resume()
            if self.menu_manager is not None:
                self.menu_manager.hide_pause()

    # ------------------------------------------------------------------
    # Race lifecycle
    # ------------------------------------------------------------------
    def _start_race(self) -> None:
        """Create and initialize the selected mode."""
        if self.current_mode is not None:
            result = (
                self.current_mode.get_result()
                if hasattr(self.current_mode, "get_result")
                else None
            )
            if result:
                self.telemetry_recorder.finish_recording(
                    {
                        "winner": result.winner_id,
                        "standings": [
                            {
                                "name": p.name,
                                "position": p.position,
                                "state": p.state.value,
                                "race_time": p.race_time,
                                "best_lap_time": (
                                    p.best_lap_time if p.best_lap_time != float("inf") else 0
                                ),
                                "lap_times": [lt.time for lt in p.lap_times],
                            }
                            for p in result.participants
                        ],
                    }
                )

        track_cfg = self.config.track
        mode_config = RaceModeConfig(
            mode=self.selected_mode,
            seed=self.selected_seed,
            theme=track_cfg.get("theme", "asphalt"),
            complexity=0.5,
            road_width=track_cfg.get("min_road_width", 12.0),
            num_laps=3,
            vehicle_preset=self.selected_vehicle,
            ai_profile=self.selected_ai_profile,
            catchup_enabled=self.config.get("race", {}).get("catchup_enabled", False),
            catchup_strength=0.1,
            ghost_car=True,
            player_vehicle_preset=self.selected_vehicle,
            player_is_human=True,
        )

        try:
            self.current_mode = create_race_mode(self.selected_mode, mode_config, self.config)
            self.current_mode.initialize(self.selected_seed)

            if self.renderer is not None and self.current_mode.track is not None:
                self.renderer.set_track(self.current_mode.track)
                self.renderer.set_vehicles(self.current_mode.vehicles)

            if self.current_mode.vehicles:
                participant_infos = [
                    {
                        "name": v.state.name or f"Car {i + 1}",
                        "is_player": i == 0,
                        "vehicle_id": v.body.id,
                    }
                    for i, v in enumerate(self.current_mode.vehicles)
                ]
                self.telemetry_recorder.start_recording(
                    seed=self.current_mode.sim_context.seed,
                    mode=self.selected_mode.value,
                    track_config=(
                        self.current_mode.track.to_dict() if self.current_mode.track else {}
                    ),
                    vehicle_config=self.current_mode.vehicles[0].config.__dict__,
                    physics_config={},
                    ai_config={},
                    training_config={},
                    participants=participant_infos,
                )

            self.current_mode.set_render_callback(self._on_render_data)
            print(f"Started {self.selected_mode.value} mode with seed {self.selected_seed}")
        except Exception as exc:  # noqa: BLE001 - report and keep the shell alive
            print(f"Failed to start race: {exc}")
            traceback.print_exc()
            self.current_mode = None

    def _on_render_data(self, data: dict[str, Any]) -> None:
        """Record telemetry from the active mode's render callback."""
        if self.renderer is not None:
            self.renderer.set_race_state(data.get("race_state", {}))

        mode = self.current_mode
        if mode is None or not mode.vehicles:
            return
        player_vehicle = mode.vehicles[0]
        state = player_vehicle.state
        last_info = getattr(mode, "last_info", None) or {}

        frame_data: dict[str, Any] = {
            "time": mode.sim_context.time,
            "position": state.position.tolist(),
            "angle": state.angle,
            "velocity": state.velocity.tolist(),
            "angular_velocity": state.angular_velocity,
            "speed": state.speed,
            "forward_speed": state.forward_speed,
            "lateral_speed": state.lateral_speed,
            "slip_angle": state.slip_angle,
            "is_drifting": state.is_drifting,
            "drift_intensity": state.drift_intensity,
            "on_road": state.on_road,
            "surface_type": state.surface_type,
            "surface_grip": state.surface_grip,
            "throttle": state.throttle,
            "brake": state.brake,
            "steering": state.steering,
            "boost_active": state.boost_active,
            "lap": int(last_info.get("laps_completed", 0)),
            "checkpoint": int(last_info.get("next_checkpoint", 0)),
            "checkpoints_crossed": int(last_info.get("checkpoints_crossed", 0)),
            "race_position": 1,
            "race_time": float(last_info.get("time", mode.sim_context.time)),
            "current_lap_time": float(last_info.get("current_lap_time", 0.0)),
            "best_lap_time": float(last_info.get("best_lap_time", 0.0)),
            "reward": 0.0,
            "total_reward": float(last_info.get("reward", 0.0)),
            "action": [state.steering, state.throttle, state.brake],
        }

        if mode.race_manager is not None:
            participant = mode.race_manager.get_participant_by_vehicle(player_vehicle.body.id)
            if participant is not None:
                frame_data.update(
                    {
                        "lap": participant.current_lap,
                        "checkpoint": participant.last_checkpoint,
                        "checkpoints_crossed": participant.checkpoints_crossed,
                        "race_position": participant.position,
                        "race_time": participant.race_time,
                        "current_lap_time": participant.current_lap_time,
                        "best_lap_time": (
                            participant.best_lap_time
                            if participant.best_lap_time != float("inf")
                            else 0
                        ),
                    }
                )

        self.telemetry_recorder.record_frame(frame_data)

    # ------------------------------------------------------------------
    # Input / update / render
    # ------------------------------------------------------------------
    def handle_events(self) -> None:
        """Pump pygame events, route them, then sample keyboard state."""
        if self.headless:
            return

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return

            if self.renderer is not None:
                renderer_action = self.renderer.handle_event(event)
                if (
                    renderer_action == "pause"
                    and self.current_mode is not None
                    and self.current_mode.running
                ):
                    self.current_mode.pause()
                    if self.menu_manager is not None:
                        self.menu_manager.show_pause()

            if self.menu_manager is not None:
                self.menu_manager.handle_event(event)

        # Sample the keyboard once per frame so held keys are tracked even
        # when no key events arrive (previously inputs went stale).
        if (
            self.current_mode is not None
            and self.current_mode.running
            and not self.current_mode.paused
            and not (self.menu_manager and self.menu_manager.is_menu_open())
        ):
            self._sample_player_input()

    def _sample_player_input(self) -> None:
        """Read the current keyboard state into the active mode."""
        keys = pygame.key.get_pressed()
        throttle = 1.0 if (keys[pygame.K_UP] or keys[pygame.K_w]) else 0.0
        brake = 1.0 if (keys[pygame.K_DOWN] or keys[pygame.K_s]) else 0.0
        steering = 0.0
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            steering = -1.0
        elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            steering = 1.0
        boost = bool(keys[pygame.K_LSHIFT] or keys[pygame.K_SPACE])
        if self.current_mode is not None:
            self.current_mode.set_player_input(throttle, brake, steering, boost)

    def update(self, dt: float) -> None:
        """Advance the active mode by one fixed simulation step."""
        if self.current_mode is None or not self.current_mode.running:
            return

        player_input = None
        if self.headless:
            player_input = {"throttle": 0, "brake": 0, "steering": 0, "boost": False}

        self.current_mode.step(dt, player_input)

        if self.renderer is not None and self.current_mode.vehicles:
            self.renderer.set_vehicles(self.current_mode.vehicles)
            self.renderer.update_camera(dt, self.current_mode.vehicles[0])

        if self.current_mode.finished:
            result = (
                self.current_mode.get_result()
                if hasattr(self.current_mode, "get_result")
                else None
            )
            if result and self.menu_manager is not None:
                standings = [
                    {
                        "name": p.name,
                        "position": p.position,
                        "state": p.state.value,
                        "race_time": p.race_time,
                        "best_lap_time": p.best_lap_time if p.best_lap_time != float("inf") else 0,
                        "lap_times": [lt.time for lt in p.lap_times],
                    }
                    for p in result.participants
                ]
                winner = next((p for p in result.participants if p.position == 1), None)
                self.menu_manager.show_results(
                    {
                        "winner": (
                            {"name": winner.name, "total_time": winner.race_time}
                            if winner
                            else None
                        ),
                        "standings": standings,
                    }
                )

    def render(self, dt: float) -> None:
        """Render one frame (no-op when headless)."""
        if self.headless or self.renderer is None:
            return
        self.renderer.render(dt)
        if self.menu_manager is not None:
            self.menu_manager.render()
        pygame.display.flip()

    def run(self) -> int:
        """Main loop: events → fixed-timestep simulation → render."""
        if not self.initialize():
            return 1

        print("Game initialized. Starting main loop...")
        dt = 1 / 60
        accumulator = 0.0

        while self.running:
            self.handle_events()
            if not self.running:
                break

            if self.current_mode is not None and self.current_mode.running:
                sim_dt = self.config.game.fixed_dt
                accumulator += dt
                # Bound catch-up so a stalled frame cannot freeze the loop.
                while accumulator >= sim_dt:
                    self.update(sim_dt)
                    accumulator -= sim_dt
                    if accumulator > 5 * sim_dt:
                        accumulator = 0.0
                        break

            self.render(dt)
            if self.clock is not None:
                dt = self.clock.tick(60) / 1000.0

        self.cleanup()
        return 0

    def cleanup(self) -> None:
        """Release mode, telemetry and renderer resources."""
        if self.current_mode is not None and hasattr(self.current_mode, "get_result"):
            result = self.current_mode.get_result()
            if result:
                self.telemetry_recorder.finish_recording({})
        if self.renderer is not None:
            self.renderer.cleanup()
        pygame.quit()


def create_game(config: Config, headless: bool = False) -> Game:
    """Factory function to create a :class:`Game`."""
    return Game(config, headless)


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m city_drive_rl.game``."""
    del argv  # the shell takes no arguments; seed/mode come from the menus
    config = load_config()
    game = create_game(config)
    return game.run()


if __name__ == "__main__":
    sys.exit(main())
