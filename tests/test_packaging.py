"""Packaging sanity: resources, entry points, metadata, imports."""

from __future__ import annotations

import importlib
import importlib.resources
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_default_yaml_resource_is_loadable():
    resource = importlib.resources.files("city_drive_rl.configs").joinpath("default.yaml")
    text = resource.read_text(encoding="utf-8")
    assert "fixed_dt" in text
    assert "safe_load" not in text  # it is data, not code


def test_cli_entry_points_resolve():
    from city_drive_rl.cli.evaluate import main as eval_main
    from city_drive_rl.cli.main import main as dispatcher_main
    from city_drive_rl.cli.train import main as train_main
    from city_drive_rl.cli.viewer import main as view_main

    for callable_ in (dispatcher_main, train_main, eval_main, view_main):
        assert callable(callable_)


def test_game_entry_point_imports_when_render_extra_present():
    import importlib.util

    if importlib.util.find_spec("pygame") is None:
        pytest.skip("pygame not installed (render extra)")
    from city_drive_rl.game import main as game_main

    assert callable(game_main)


def test_pyproject_metadata_matches_assignment():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        tomllib = pytest.importorskip("tomli")

    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]

    assert project["name"] == "city-drive-rl"
    assert project["requires-python"] == ">=3.10"

    extras = project["optional-dependencies"]
    for extra in ("rl", "render", "tensorboard", "dev", "full"):
        assert extra in extras, extra

    # Core dependencies stay minimal.
    core = " ".join(project["dependencies"]).lower()
    assert "numpy" in core
    assert "gymnasium" in core
    assert "pyyaml" in core
    assert "pygame" not in core
    assert "stable-baselines3" not in core

    scripts = project["scripts"]
    assert scripts["city-drive"] == "city_drive_rl.cli.main:main"
    assert scripts["city-drive-train"] == "city_drive_rl.cli.train:main"
    assert scripts["city-drive-eval"] == "city_drive_rl.cli.evaluate:main"
    assert scripts["city-drive-view"] == "city_drive_rl.cli.viewer:main"
    # Guarded target: resolves without pygame and prints an actionable
    # install hint instead of a raw traceback when the extra is missing.
    assert scripts["city-drive-game"] == "city_drive_rl.cli.main:game_main"


def test_no_sys_path_hacks_in_package():
    package_root = REPO_ROOT / "src" / "city_drive_rl"
    offenders = []
    for path in package_root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "sys.path" in text:
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == [], f"sys.path manipulation found in: {', '.join(offenders)}"


def test_public_import_surface():
    import city_drive_rl

    for name in city_drive_rl.__all__:
        assert hasattr(city_drive_rl, name), name

    # Subpackage exports resolve too.
    import city_drive_rl.ai as ai
    import city_drive_rl.core as core
    import city_drive_rl.modes as modes
    import city_drive_rl.telemetry as telemetry
    import city_drive_rl.track as track
    import city_drive_rl.vehicles as vehicles

    for module in (core, track, vehicles, ai, modes, telemetry):
        for name in module.__all__:
            assert hasattr(module, name), f"{module.__name__}.{name}"


def test_registration_checker_entry_point_target():
    import gymnasium as gym

    import city_drive_rl

    spec = gym.spec(city_drive_rl.ENV_ID)
    entry_point = str(spec.entry_point)
    assert entry_point.startswith("city_drive_rl")
    # Resolvable without pygame/SB3 installed.
    module_name, attr = entry_point.split(":")
    module = importlib.import_module(module_name)
    assert callable(getattr(module, attr))
