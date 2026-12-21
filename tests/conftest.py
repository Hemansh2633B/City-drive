"""Shared fixtures for the City Drive test suite."""

from __future__ import annotations

import os

# Headless-friendly SDL backends for the whole suite (pygame tests and
# the interactive viewer smoke test).  Set before pygame is imported.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from city_drive_rl.ai.training_env import RacingEnv, TrainingConfig
from city_drive_rl.core.config import load_config


@pytest.fixture
def game_config():
    """The packaged default configuration."""
    return load_config()


@pytest.fixture
def training_config():
    """A single-agent training config with the curriculum disabled."""
    config = TrainingConfig()
    config.curriculum["enabled"] = False
    return config


@pytest.fixture
def env(game_config, training_config):
    """A short-lived vector-observation environment."""
    environment = RacingEnv(config=training_config, game_config=game_config)
    yield environment
    environment.close()
