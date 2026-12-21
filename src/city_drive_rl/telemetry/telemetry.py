"""
Telemetry and Replay System

Handles recording, exporting, and replaying race data.
"""

import csv
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

__all__ = [
    "TelemetryFrame",
    "ReplayData",
    "TelemetryRecorder",
    "ReplayPlayer",
    "REPLAY_FORMAT_VERSION",
]

logger = logging.getLogger("city_drive_rl.telemetry")

#: Version tag written into exported replay JSON files.
REPLAY_FORMAT_VERSION = "1.0"


@dataclass
class TelemetryFrame:
    """Single frame of telemetry data."""
    step: int
    time: float
    # Vehicle state
    position: list[float]  # [x, y]
    angle: float
    velocity: list[float]  # [vx, vy]
    angular_velocity: float
    speed: float
    forward_speed: float
    lateral_speed: float
    slip_angle: float
    is_drifting: bool
    drift_intensity: float
    on_road: bool
    surface_type: str
    surface_grip: float
    # Inputs
    throttle: float
    brake: float
    steering: float
    boost_active: bool
    # Race state
    lap: int
    checkpoint: int
    checkpoints_crossed: int
    race_position: int
    race_time: float
    current_lap_time: float
    best_lap_time: float
    # Rewards (for training)
    reward: float = 0.0
    total_reward: float = 0.0
    action: list[float] | None = None


@dataclass
class ReplayData:
    """
    Complete replay data for a race or training episode.

    ``version`` is the replay *format* version (see
    :data:`REPLAY_FORMAT_VERSION`), not a package release number.
    """
    version: str = REPLAY_FORMAT_VERSION
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    seed: int | str = 0
    mode: str = "unknown"

    # Configuration
    track_config: dict[str, Any] = field(default_factory=dict)
    vehicle_config: dict[str, Any] = field(default_factory=dict)
    physics_config: dict[str, Any] = field(default_factory=dict)
    ai_config: dict[str, Any] = field(default_factory=dict)
    training_config: dict[str, Any] = field(default_factory=dict)

    # Race setup
    num_participants: int = 1
    participant_names: list[str] = field(default_factory=list)
    num_laps: int = 3

    # Frame data
    frames: list[TelemetryFrame] = field(default_factory=list)

    # Results
    results: dict[str, Any] = field(default_factory=dict)

    # Random states for exact replay
    rng_states: dict[str, Any] = field(default_factory=dict)


class TelemetryRecorder:
    """
    Records telemetry during simulation.

    Features:
    - Configurable logging frequency
    - Multiple export formats (JSON, CSV)
    - Automatic file rotation
    - Compression support
    - Memory-efficient streaming
    """

    def __init__(self, config: dict[str, Any], output_dir: str = "logs"):
        """
        Create a recorder.

        Directories are created lazily on first save so merely
        constructing a recorder never touches the filesystem.
        """
        if not isinstance(config, dict):
            raise TypeError(f"config must be a dict, got {type(config).__name__}.")
        self.config = config
        self.output_dir = Path(output_dir)

        self.enabled = config.get('enabled', True)
        self.log_frequency = max(1, int(config.get('log_frequency', 1)))
        self.export_format = config.get('export_format', 'json')
        if self.export_format not in ('json', 'csv', 'both'):
            raise ValueError(
                f"telemetry.export_format must be 'json', 'csv', or 'both', "
                f"got {self.export_format!r}"
            )
        self.save_replays = config.get('save_replays', True)
        replay_dir = Path(config.get("replay_dir", "replays"))
        # Relative replay directories resolve against output_dir so callers
        # (and tests) can redirect every artefact with one argument.
        self.replay_dir = (
            replay_dir if replay_dir.is_absolute() else self.output_dir / replay_dir
        )
        self.include_observations = config.get('include_observations', False)
        self.include_actions = config.get('include_actions', True)
        self.include_rewards = config.get('include_rewards', True)
        self.compression = config.get('compression', False)

        # Current session
        self.current_replay: ReplayData | None = None
        self.current_episode = 0
        self.frame_count = 0
        self.step_count = 0

    def start_recording(self, seed: int | str, mode: str,
                        track_config: dict, vehicle_config: dict,
                        physics_config: dict, ai_config: dict,
                        training_config: dict,
                        participants: list[dict]) -> None:
        """Start a new recording session."""
        if not self.enabled:
            return

        self.current_replay = ReplayData(
            seed=seed,
            mode=mode,
            track_config=track_config,
            vehicle_config=vehicle_config,
            physics_config=physics_config,
            ai_config=ai_config,
            training_config=training_config,
            num_participants=len(participants),
            participant_names=[p.get('name', f'Car {i+1}') for i, p in enumerate(participants)],
            num_laps=track_config.get('num_laps', 3)
        )
        self.frame_count = 0
        self.step_count = 0

    def record_frame(self, frame_data: dict[str, Any]) -> None:
        """Record a single frame of telemetry."""
        if not self.enabled or self.current_replay is None:
            return

        self.step_count += 1

        # Only log at configured frequency
        if self.step_count % self.log_frequency != 0:
            return

        frame = TelemetryFrame(
            step=self.step_count,
            time=frame_data.get('time', 0),
            position=frame_data.get('position', [0, 0]),
            angle=frame_data.get('angle', 0),
            velocity=frame_data.get('velocity', [0, 0]),
            angular_velocity=frame_data.get('angular_velocity', 0),
            speed=frame_data.get('speed', 0),
            forward_speed=frame_data.get('forward_speed', 0),
            lateral_speed=frame_data.get('lateral_speed', 0),
            slip_angle=frame_data.get('slip_angle', 0),
            is_drifting=frame_data.get('is_drifting', False),
            drift_intensity=frame_data.get('drift_intensity', 0),
            on_road=frame_data.get('on_road', True),
            surface_type=frame_data.get('surface_type', 'asphalt'),
            surface_grip=frame_data.get('surface_grip', 1.0),
            throttle=frame_data.get('throttle', 0),
            brake=frame_data.get('brake', 0),
            steering=frame_data.get('steering', 0),
            boost_active=frame_data.get('boost_active', False),
            lap=frame_data.get('lap', 0),
            checkpoint=frame_data.get('checkpoint', 0),
            checkpoints_crossed=frame_data.get('checkpoints_crossed', 0),
            race_position=frame_data.get('race_position', 1),
            race_time=frame_data.get('race_time', 0),
            current_lap_time=frame_data.get('current_lap_time', 0),
            best_lap_time=frame_data.get('best_lap_time', 0),
            reward=frame_data.get('reward', 0) if self.include_rewards else 0,
            total_reward=frame_data.get('total_reward', 0) if self.include_rewards else 0,
            action=frame_data.get('action') if self.include_actions else None
        )

        self.current_replay.frames.append(frame)
        self.frame_count += 1

    def record_rng_state(self, rng_states: dict[str, Any]) -> None:
        """Record RNG states for exact replay."""
        if self.current_replay:
            self.current_replay.rng_states = rng_states

    def finish_recording(self, results: dict[str, Any]) -> str | None:
        """Finish recording and save to file."""
        if not self.enabled or self.current_replay is None:
            return None

        self.current_replay.results = results

        # Generate filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        seed_str = str(self.current_replay.seed).replace('/', '_')
        filename = f"replay_{self.current_replay.mode}_{seed_str}_{timestamp}"

        saved_files = []
        self.replay_dir.mkdir(parents=True, exist_ok=True)

        # Save as JSON
        if self.export_format in ('json', 'both'):
            json_path = self.replay_dir / f"{filename}.json"
            self._save_json(json_path)
            saved_files.append(str(json_path))

        # Save as CSV
        if self.export_format in ('csv', 'both'):
            csv_path = self.replay_dir / f"{filename}.csv"
            self._save_csv(csv_path)
            saved_files.append(str(csv_path))

        if saved_files:
            logger.info(
                "Replay saved: %s (%s frames)", ", ".join(saved_files), self.frame_count
            )

        self.current_replay = None
        return saved_files[0] if saved_files else None

    def _save_json(self, path: Path) -> None:
        """Save replay as JSON (safe: plain data, no code execution on load)."""
        data = asdict(self.current_replay)
        data['frames'] = [asdict(f) for f in self.current_replay.frames]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, default=str)

    def _save_csv(self, path: Path) -> None:
        """Save replay frames as CSV."""
        if not self.current_replay.frames:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)

            # Header
            headers = [
                'step', 'time', 'pos_x', 'pos_y', 'angle', 'vel_x', 'vel_y',
                'angular_vel', 'speed', 'forward_speed', 'lateral_speed',
                'slip_angle', 'is_drifting', 'drift_intensity', 'on_road',
                'surface_type', 'surface_grip', 'throttle', 'brake', 'steering',
                'boost_active', 'lap', 'checkpoint', 'checkpoints_crossed',
                'race_position', 'race_time', 'current_lap_time', 'best_lap_time'
            ]

            if self.include_rewards:
                headers.extend(['reward', 'total_reward'])
            if self.include_actions:
                headers.extend(['action_steering', 'action_throttle', 'action_brake'])

            writer.writerow(headers)

            # Data rows
            for frame in self.current_replay.frames:
                row = [
                    frame.step, frame.time,
                    frame.position[0], frame.position[1],
                    frame.angle,
                    frame.velocity[0], frame.velocity[1],
                    frame.angular_velocity,
                    frame.speed, frame.forward_speed, frame.lateral_speed,
                    frame.slip_angle, frame.is_drifting, frame.drift_intensity,
                    frame.on_road, frame.surface_type, frame.surface_grip,
                    frame.throttle, frame.brake, frame.steering,
                    frame.boost_active, frame.lap, frame.checkpoint,
                    frame.checkpoints_crossed, frame.race_position,
                    frame.race_time, frame.current_lap_time, frame.best_lap_time
                ]

                if self.include_rewards:
                    row.extend([frame.reward, frame.total_reward])
                if self.include_actions and frame.action:
                    row.extend(frame.action)
                elif self.include_actions:
                    row.extend([0, 0, 0])

                writer.writerow(row)

    def export_telemetry_csv(self, telemetry: list[dict], filepath: str) -> None:
        """Export raw telemetry list to CSV."""
        if not telemetry:
            return

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)

            # Get all keys from first entry
            keys = list(telemetry[0].keys())
            writer.writerow(keys)

            for entry in telemetry:
                row = []
                for k in keys:
                    v = entry.get(k)
                    if isinstance(v, (list, dict)):
                        row.append(json.dumps(v))
                    else:
                        row.append(v)
                writer.writerow(row)


class ReplayPlayer:
    """
    Plays back recorded replays.

    Can be used for:
    - Visual replay
    - Analysis
    - Ghost car generation
    - Deterministic verification
    """

    def __init__(self, replay_data: ReplayData):
        self.replay_data = replay_data
        self.current_frame = 0
        self.playing = False
        self.speed = 1.0

    @classmethod
    def load(cls, filepath: str) -> 'ReplayPlayer':
        """
        Load a replay from a JSON file.

        The JSON is parsed with the standard library (no code execution);
        frames are validated field by field so corrupted files fail with an
        actionable error instead of a confusing ``TypeError``.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        ValueError
            If the file is not valid JSON, is not a replay document, or
            contains malformed frames.
        """
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Replay file not found: {path}")
        if path.suffix != '.json':
            raise ValueError(
                f"Unsupported replay format {path.suffix!r} for {path}; "
                "only .json replays are supported."
            )
        try:
            with path.open('r', encoding='utf-8') as f:
                data = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Replay file {path} is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(
                f"Replay file {path} must contain a JSON object, got "
                f"{type(data).__name__}."
            )
        version = str(data.get("version", REPLAY_FORMAT_VERSION))
        if version.split(".")[0] != REPLAY_FORMAT_VERSION.split(".")[0]:
            raise ValueError(
                f"Replay file {path} uses format version {version!r}, but this "
                f"build reads {REPLAY_FORMAT_VERSION!r}. Re-record the replay "
                "with the current version."
            )
        frames_raw = data.get('frames', [])
        if not isinstance(frames_raw, list):
            raise ValueError(f"Replay file {path}: 'frames' must be a list.")

        frame_fields = {f.name for f in TelemetryFrame.__dataclass_fields__.values()}
        frames: list[TelemetryFrame] = []
        for i, frame in enumerate(frames_raw):
            if not isinstance(frame, dict):
                raise ValueError(
                    f"Replay file {path}: frame {i} must be an object, got "
                    f"{type(frame).__name__}."
                )
            unknown = sorted(set(frame) - frame_fields)
            if unknown:
                raise ValueError(
                    f"Replay file {path}: frame {i} has unknown fields {unknown}."
                )
            missing = sorted(frame_fields - set(frame))
            if missing:
                raise ValueError(
                    f"Replay file {path}: frame {i} is missing fields {missing}."
                )
            try:
                frames.append(TelemetryFrame(**frame))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Replay file {path}: frame {i} is malformed: {exc}"
                ) from exc

        replay = ReplayData(
            version=data.get('version', REPLAY_FORMAT_VERSION),
            timestamp=data.get('timestamp', ''),
            seed=data.get('seed', 0),
            mode=data.get('mode', ''),
            track_config=data.get('track_config', {}),
            vehicle_config=data.get('vehicle_config', {}),
            physics_config=data.get('physics_config', {}),
            ai_config=data.get('ai_config', {}),
            training_config=data.get('training_config', {}),
            num_participants=data.get('num_participants', 1),
            participant_names=data.get('participant_names', []),
            num_laps=data.get('num_laps', 3),
            frames=frames,
            results=data.get('results', {}),
            rng_states=data.get('rng_states', {}),
        )
        return cls(replay)

    def get_frame(self, index: int) -> TelemetryFrame | None:
        """Get frame by index."""
        if 0 <= index < len(self.replay_data.frames):
            return self.replay_data.frames[index]
        return None

    def get_current_frame(self) -> TelemetryFrame | None:
        """Get current playback frame."""
        return self.get_frame(self.current_frame)

    def step(self) -> TelemetryFrame | None:
        """Advance to next frame."""
        if self.current_frame < len(self.replay_data.frames) - 1:
            self.current_frame += 1
            return self.replay_data.frames[self.current_frame]
        return None

    def seek(self, frame_index: int) -> TelemetryFrame | None:
        """Seek to specific frame."""
        self.current_frame = max(0, min(frame_index, len(self.replay_data.frames) - 1))
        return self.get_current_frame()

    def seek_time(self, time: float) -> TelemetryFrame | None:
        """Seek to specific time."""
        for i, frame in enumerate(self.replay_data.frames):
            if frame.time >= time:
                self.current_frame = i
                return frame
        self.current_frame = len(self.replay_data.frames) - 1
        return self.get_current_frame()

    def play(self) -> None:
        """Start playback."""
        self.playing = True

    def pause(self) -> None:
        """Pause playback."""
        self.playing = False

    def set_speed(self, speed: float) -> None:
        """Set playback speed."""
        self.speed = max(0.1, min(10.0, speed))

    def get_duration(self) -> float:
        """Get total replay duration in seconds."""
        if self.replay_data.frames:
            return self.replay_data.frames[-1].time
        return 0.0

    def get_frame_count(self) -> int:
        """Get total frame count."""
        return len(self.replay_data.frames)

    def get_ghost_data(self) -> list[dict]:
        """Get ghost car data (position, angle, inputs over time)."""
        ghost = []
        for frame in self.replay_data.frames:
            ghost.append({
                'time': frame.time,
                'position': frame.position,
                'angle': frame.angle,
                'speed': frame.speed,
                'throttle': frame.throttle,
                'brake': frame.brake,
                'steering': frame.steering
            })
        return ghost

