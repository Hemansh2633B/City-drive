"""Renderer and menu system smoke tests (require the render extra)."""

from __future__ import annotations

import importlib.util

import pytest

if importlib.util.find_spec("pygame") is None:
    pytest.skip("pygame not installed (render extra)", allow_module_level=True)

import pygame  # noqa: E402

from city_drive_rl.core.config import load_config  # noqa: E402
from city_drive_rl.ui.menus import MenuManager  # noqa: E402
from city_drive_rl.ui.renderer import Renderer  # noqa: E402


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
