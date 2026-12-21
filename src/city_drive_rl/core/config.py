"""
Configuration management.

Loads the packaged default YAML configuration (or a user-supplied file) into
:class:`Config`, a read/write mapping with nested attribute access, and
provides :class:`SimulationContext`, the per-episode container for
deterministic RNG streams and simulation time.

The default configuration ships inside the package (``default.yaml``) and is
loaded through :mod:`importlib.resources`, so it works from an installed
wheel regardless of the current working directory.  No global mutable
configuration singleton exists: every :func:`load_config` call returns an
independent :class:`Config` instance.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from city_drive_rl.core.random import DeterministicRNG, SeededRandomStreams

__all__ = [
    "ConfigError",
    "Config",
    "load_config",
    "load_config_with_overrides",
    "SimulationContext",
]


class ConfigError(Exception):
    """Raised when configuration data is missing, malformed, or invalid."""


class Config:
    """
    Configuration manager with nested attribute and item access.

    Nested dictionaries are wrapped in :class:`Config` recursively, so both
    ``config.game.fixed_dt`` and ``config["game"]["fixed_dt"]`` work.
    ``to_dict()`` converts back to plain dictionaries.

    Parameters
    ----------
    data:
        Mapping of configuration values.  Must be a mapping; a :class:`Config`
        instance is unwrapped to its underlying dict.
    source:
        Optional human-readable origin (file path or ``"<default>"``) used in
        error messages.
    """

    def __init__(self, data: dict[str, Any], source: str = "<dict>") -> None:
        if isinstance(data, Config):
            data = data.to_dict()
        if not isinstance(data, dict):
            raise ConfigError(
                f"Configuration root must be a mapping, got {type(data).__name__} "
                f"(source: {source})."
            )
        self._source = source
        self._data: dict[str, Any] = dict(data)
        self._wrap_dicts()

    @property
    def source(self) -> str:
        """Where this configuration came from (file path or ``"<dict>"``)."""
        return self._source

    def _wrap_dicts(self) -> None:
        for key, value in self._data.items():
            if isinstance(value, dict):
                self._data[key] = Config(value, source=f"{self._source}.{key}")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(
                f"Config has no attribute {name!r} (source: {self._source}). "
                f"Available keys: {sorted(self._data)}"
            ) from None

    def __setattr__(self, name: str, value: Any) -> None:
        # Private/internal attributes go through normal object storage.
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            self[name] = value

    def __getitem__(self, key: str) -> Any:
        try:
            return self._data[key]
        except KeyError:
            raise KeyError(
                f"Config has no key {key!r} (source: {self._source}). "
                f"Available keys: {sorted(self._data)}"
            ) from None

    def __setitem__(self, key: str, value: Any) -> None:
        if isinstance(value, dict):
            self._data[key] = Config(value, source=f"{self._source}.{key}")
        else:
            self._data[key] = value

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Config):
            return self.to_dict() == other.to_dict()
        if isinstance(other, dict):
            return self.to_dict() == other
        return NotImplemented

    def get(self, key: str, default: Any = None) -> Any:
        """Return the value for ``key`` or ``default`` if absent."""
        return self._data.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        """Convert back to a plain nested dictionary."""
        result: dict[str, Any] = {}
        for key, value in self._data.items():
            if isinstance(value, Config):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result

    def update(self, other: Mapping[str, Any]) -> None:
        """Recursively merge values from another mapping into this config."""
        if not isinstance(other, Mapping):
            raise ConfigError(
                f"Config.update expects a mapping, got {type(other).__name__}."
            )
        for key, value in other.items():
            if (
                key in self._data
                and isinstance(self._data[key], Config)
                and isinstance(value, dict)
            ):
                self._data[key].update(value)
            else:
                self[key] = value

    def require(self, *keys: str) -> None:
        """Raise :class:`ConfigError` if any dotted key path is missing."""
        for key in keys:
            node: Any = self
            path = []
            for part in key.split("."):
                path.append(part)
                if not isinstance(node, Config) or part not in node:
                    raise ConfigError(
                        f"Missing required configuration key {'.'.join(path)!r} "
                        f"(source: {self._source})."
                    )
                node = node[part]

    def __repr__(self) -> str:
        return f"Config(source={self._source!r}, keys={sorted(self._data)})"


def _validate_default_data(data: Any, source: str) -> dict[str, Any]:
    """Validate the structure of the default configuration file."""
    if not isinstance(data, dict):
        raise ConfigError(
            f"Configuration root must be a mapping, got {type(data).__name__} "
            f"(source: {source})."
        )
    cfg = Config(data, source=source)

    # Required sections and keys the simulation depends on.
    try:
        cfg.require("game.fixed_dt", "game.physics_substeps", "track.min_road_width")
    except ConfigError:
        raise

    fixed_dt = cfg.game.fixed_dt
    if not isinstance(fixed_dt, (int, float)) or isinstance(fixed_dt, bool) or fixed_dt <= 0:
        raise ConfigError(
            f"game.fixed_dt must be a positive number (got {fixed_dt!r}; source: {source})."
        )
    substeps = cfg.game.physics_substeps
    if not isinstance(substeps, int) or isinstance(substeps, bool) or substeps < 1:
        raise ConfigError(
            f"game.physics_substeps must be an integer >= 1 (got {substeps!r}; "
            f"source: {source})."
        )
    min_width = cfg.track.min_road_width
    if not isinstance(min_width, (int, float)) or isinstance(min_width, bool) or min_width <= 0:
        raise ConfigError(
            f"track.min_road_width must be a positive number (got {min_width!r}; "
            f"source: {source})."
        )
    log_freq = cfg.get("telemetry", Config({})).get("log_frequency", 1)
    if not isinstance(log_freq, int) or isinstance(log_freq, bool) or log_freq < 1:
        raise ConfigError(
            f"telemetry.log_frequency must be an integer >= 1 (got {log_freq!r}; "
            f"source: {source})."
        )
    return data


def load_config(
    config_path: str | Path | None = None, *, validate: bool = True
) -> Config:
    """
    Load a configuration from YAML.

    Parameters
    ----------
    config_path:
        Path to a YAML file.  When ``None`` (default), the packaged
        ``default.yaml`` resource is used, which works from any working
        directory in an installed distribution.
    validate:
        When ``True`` (default), the result must contain the essential
        simulation keys (``game.fixed_dt``, ``game.physics_substeps``,
        ``track.min_road_width``) with sane values.  Override fragments
        load with ``validate=False``; the merged result is validated by
        :func:`load_config_with_overrides`.

    Returns
    -------
    Config
        An independent configuration instance (freshly loaded each call).

    Raises
    ------
    FileNotFoundError
        If ``config_path`` does not exist.
    ConfigError
        If the file is not valid YAML, is not a mapping, or fails
        structural validation.
    """
    if config_path is None:
        try:
            text = (
                resources.files("city_drive_rl.configs")
                .joinpath("default.yaml")
                .read_text(encoding="utf-8")
            )
        except (FileNotFoundError, ModuleNotFoundError, OSError) as exc:
            raise ConfigError(
                "Packaged default configuration 'city_drive_rl/configs/default.yaml' "
                "is missing from the installation. Reinstall the package with: "
                "python -m pip install --force-reinstall city-drive-rl"
            ) from exc
        source = "<default>"
    else:
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"Cannot read configuration file {path}: {exc}") from exc
        source = str(path)

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in configuration {source}: {exc}") from exc

    if data is None:
        raise ConfigError(f"Configuration {source} is empty.")
    if validate:
        _validate_default_data(data, source)
    elif not isinstance(data, dict):
        raise ConfigError(
            f"Configuration root must be a mapping, got {type(data).__name__} "
            f"(source: {source})."
        )
    return Config(data, source=source)


def load_config_with_overrides(
    base_path: str | Path | None, override_paths: list
) -> Config:
    """
    Load a base configuration and recursively apply override files in order.

    Parameters
    ----------
    base_path:
        Base YAML path, or ``None`` for the packaged default.
    override_paths:
        Iterable of YAML paths merged on top of the base in order; later
        files win on conflicts.

    Raises
    ------
    FileNotFoundError, ConfigError
        As :func:`load_config`.
    """
    config = load_config(base_path)
    for override_path in override_paths:
        override = load_config(override_path, validate=False)
        config.update(override.to_dict())
    # The merged result must still satisfy the structural requirements.
    _validate_default_data(config.to_dict(), f"<merged from {base_path or 'default'}>")
    return config


class SimulationContext:
    """
    Per-episode simulation state for deterministic execution.

    Holds the configuration, named RNG streams, step/frame counters and the
    fixed timestep used by the physics and environment.

    Parameters
    ----------
    config:
        Simulation configuration (must provide ``game.fixed_dt`` and
        ``game.physics_substeps``).
    seed:
        Master seed for the RNG streams (int, str, or bytes).  ``None``
        draws a non-deterministic seed from system entropy.

    Attributes
    ----------
    dt: float
        Fixed timestep in seconds (``config.game.fixed_dt``).
    substeps: int
        Physics substeps per step (``config.game.physics_substeps``).
    sub_dt: float
        Duration of one physics substep (``dt / substeps``).
    step_count: int
        Number of :meth:`advance_step` calls since construction.
    time: float
        Simulated time in seconds (``step_count * dt``).
    """

    def __init__(
        self,
        config: Config,
        seed: int | str | bytes | None = None,
    ) -> None:
        if not isinstance(config, Config):
            raise TypeError(f"config must be a Config, got {type(config).__name__}.")
        config.require("game.fixed_dt", "game.physics_substeps")
        self.config = config
        self.seed = seed
        self.rng_streams = SeededRandomStreams(seed if seed is not None else 0)
        self.step_count = 0
        self.frame_count = 0
        self.time = 0.0
        self.dt = float(config.game.fixed_dt)
        self.substeps = int(config.game.physics_substeps)
        self.sub_dt = self.dt / self.substeps

    def get_rng(self, name: str) -> DeterministicRNG:
        """Get the named random stream (created on first access)."""
        return self.rng_streams.get_stream(name)

    def advance_step(self) -> None:
        """Advance simulation time by one fixed step."""
        self.step_count += 1
        self.time = self.step_count * self.dt

    def advance_frame(self) -> None:
        """Advance the render-frame counter by one."""
        self.frame_count += 1

    def get_state(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the context state."""
        return {
            "seed": self.seed,
            "step_count": self.step_count,
            "frame_count": self.frame_count,
            "time": self.time,
            "rng_state": self.rng_streams.get_state(),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        """
        Restore a snapshot produced by :meth:`get_state`.

        Raises
        ------
        KeyError, ValueError
            If the snapshot is missing keys or is malformed.
        """
        try:
            self.step_count = int(state["step_count"])
            self.frame_count = int(state["frame_count"])
            self.time = float(state["time"])
            rng_state = state["rng_state"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Invalid simulation-context snapshot: expected keys "
                "'step_count', 'frame_count', 'time', 'rng_state'."
            ) from exc
        self.seed = state.get("seed", self.seed)
        self.rng_streams.set_state(rng_state)
