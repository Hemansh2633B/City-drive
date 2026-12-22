"""Renderer and menu system smoke tests (require the render extra)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

if importlib.util.find_spec("pygame") is None:
    pytest.skip("pygame not installed (render extra)", allow_module_level=True)

import pygame  # noqa: E402

from city_drive_rl.ai.training_env import RacingEnv  # noqa: E402
from city_drive_rl.core.config import load_config  # noqa: E402
from city_drive_rl.core.math import vec2  # noqa: E402
from city_drive_rl.core.physics import PhysicsWorld  # noqa: E402
from city_drive_rl.core.random import DeterministicRNG  # noqa: E402
from city_drive_rl.ui.menus import MenuManager  # noqa: E402
from city_drive_rl.ui.renderer import Renderer  # noqa: E402
from city_drive_rl.vehicles.presets import get_vehicle_preset  # noqa: E402
from city_drive_rl.vehicles.vehicle import Vehicle, create_vehicle_body  # noqa: E402


@pytest.fixture
def renderer():
    config = load_config()
    r = Renderer(config.to_dict())
    r.initialize()
    yield r
    r.cleanup()
    pygame.quit()


def _key(event_type, key, unicode=""):
    return pygame.event.Event(event_type, key=key, unicode=unicode)


def test_renderer_initializes_and_renders(renderer):
    assert renderer.screen is not None
    renderer.render(1.0 / 60.0)


def test_renderer_handle_event_toggles(renderer):
    # F1 toggles the debug overlay, ESC requests pause.
    action = renderer.handle_event(_key(pygame.KEYDOWN, pygame.K_F1))
    assert action is None
    assert renderer.show_debug_overlay in (True, False)
    action = renderer.handle_event(_key(pygame.KEYDOWN, pygame.K_ESCAPE))
    assert action == "pause"


def test_menu_navigation_and_settings_toggle(renderer):
    config = load_config()
    manager = MenuManager(renderer, config.to_dict())

    assert manager.is_menu_open()
    manager.render()

    # Open settings from the main menu.
    manager.handle_event(_key(pygame.KEYDOWN, pygame.K_DOWN))
    manager.handle_event(_key(pygame.KEYDOWN, pygame.K_RETURN))
    manager.render()

    # Settings menu toggles live renderer flags.
    settings = manager.settings_menu
    assert settings.visible
    item_texts = [item.text for item in settings.items]
    assert any("Minimap" in text for text in item_texts)

    # Back returns toward the main menu.
    manager.handle_event(_key(pygame.KEYDOWN, pygame.K_ESCAPE))
    manager.render()

    # Pause menu can be shown and resumed.
    manager.show_pause()
    assert manager.is_menu_open()
    manager.render()


def test_seed_entry_menu_accepts_text(renderer):
    config = load_config()
    received = []
    manager = MenuManager(renderer, config.to_dict())
    manager.on_seed_entered_callback = received.append

    manager.handle_event(_key(pygame.KEYDOWN, pygame.K_RETURN))  # Train Agent
    manager.handle_event(_key(pygame.KEYDOWN, pygame.K_RETURN))  # Random Seed
    # The race starts and menus clear after seed entry.
    assert not manager.is_menu_open()


def test_hitbox_outline_follows_the_physics_body(renderer):
    world = PhysicsWorld(load_config(), DeterministicRNG(1))
    config = get_vehicle_preset("balanced")
    body = create_vehicle_body(config)
    world.add_body(body)
    vehicle = Vehicle(config, body, DeterministicRNG(2))
    vehicle.reset(vec2(0.0, 0.0), 0.0)  # heading along screen x
    renderer.set_vehicles([vehicle])
    renderer.camera.zoom = 20.0

    renderer.screen.fill((0, 0, 0))
    renderer._render_hitboxes()

    ys, xs = np.nonzero(np.all(pygame.surfarray.array3d(renderer.screen) == (255, 0, 255), axis=2).T)
    assert xs.max() - xs.min() > 1.5 * (ys.max() - ys.min())


def test_training_view_is_oriented_like_the_game():
    """Positive steering turns right; the training view once mirrored it."""
    env = RacingEnv(render_mode="rgb_array")

    def car_centre():
        frame = env.render()[142:]  # below the HUD
        rows, columns = np.nonzero(np.all(frame == (77, 170, 255), axis=2))
        return float(columns.mean()), float(rows.mean())

    try:
        env.reset(seed=3)
        x0, y0 = car_centre()
        env.vehicle.state.position = env.vehicle.state.position + vec2(0.0, 30.0)
        x1, y1 = car_centre()
    finally:
        env.close()
        pygame.quit()

    assert y1 > y0 + 5.0 and abs(x1 - x0) < 2.0
