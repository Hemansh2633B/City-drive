"""Configuration loading, validation and packaged defaults."""

from __future__ import annotations

import importlib.resources

import pytest

from city_drive_rl.core.config import (
    Config,
    ConfigError,
    SimulationContext,
    load_config,
    load_config_with_overrides,
)


def test_default_yaml_ships_with_the_package():
    resource = importlib.resources.files("city_drive_rl.configs").joinpath("default.yaml")
    assert resource.is_file(), "configs/default.yaml must be packaged"


def test_load_config_returns_wrapped_defaults():
    config = load_config()
    assert isinstance(config, Config)
    assert config.game.fixed_dt > 0
    assert config.game.physics_substeps >= 1
    assert config.track.min_road_width > 0
    assert config.track.theme in {
        "asphalt", "desert", "snow", "grassland", "neon", "industrial", "dirt",
    }
    assert config.telemetry.enabled in (True, False)
    assert config.race.catchup_enabled in (True, False)


def test_load_config_from_path_roundtrips(tmp_path):
    import yaml

    original = load_config()
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(original.to_dict()), encoding="utf-8")
    reloaded = load_config(str(path))
    assert reloaded.to_dict() == original.to_dict()


def test_override_files_apply_in_order(tmp_path):
    # Base is the packaged default; the override is a partial fragment.
    over1 = tmp_path / "over1.yaml"
    over1.write_text("track:\n  theme: snow\n", encoding="utf-8")
    over2 = tmp_path / "over2.yaml"
    over2.write_text("game:\n  fixed_dt: 0.02\n", encoding="utf-8")

    merged = load_config_with_overrides(None, [str(over1), str(over2)])
    assert merged.track.theme == "snow"
    assert merged.game.fixed_dt == 0.02
    # Untouched keys keep their defaults.
    assert merged.track.min_road_width == 8.0

    # Partial overrides load standalone with validate=False ...
    fragment = load_config(str(over1), validate=False)
    assert fragment.track.theme == "snow"
    # ... but a partial file as a full config fails validation.
    with pytest.raises(ConfigError, match="Missing"):
        load_config(str(over1))


def test_missing_dotted_keys_raise_config_error():
    config = load_config()
    config.require("game.fixed_dt")  # present: no raise
    with pytest.raises(ConfigError, match="Missing"):
        config.require("definitely.not.here")


def test_config_rejects_non_mapping_root(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(str(path))


def test_simulation_context_is_seeded_and_deterministic():
    config = load_config()
    ctx1 = SimulationContext(config, 99)
    ctx2 = SimulationContext(config, 99)
    for _ in range(20):
        ctx1.advance_step()
        ctx2.advance_step()
        assert ctx1.get_rng("test").random() == ctx2.get_rng("test").random()
    assert ctx1.step_count == ctx2.step_count
    assert ctx1.time == pytest.approx(ctx2.time)

    state = ctx1.get_state()
    ctx1.advance_step()
    ctx1.set_state(state)
    assert ctx1.step_count == state["step_count"]


def test_simulation_context_rejects_bad_seed():
    config = load_config()
    with pytest.raises((TypeError, ValueError)):
        SimulationContext(config, 3.14)  # floats are not valid seeds
    # String seeds are supported (hashed deterministically).
    ctx = SimulationContext(config, "episode-seed")
    assert ctx.get_rng("x").random() == SimulationContext(config, "episode-seed").get_rng("x").random()
