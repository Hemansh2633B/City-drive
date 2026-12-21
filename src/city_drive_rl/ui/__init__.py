"""
Pygame rendering and menu system (requires the ``render`` extra).

Importing this subpackage imports pygame; install
``city-drive-rl[render]`` first.
"""

from city_drive_rl.ui.menus import (
    MainMenu,
    Menu,
    MenuItem,
    MenuManager,
    ModeSelectMenu,
    PauseMenu,
    ResultsMenu,
    SeedEntryMenu,
    SettingsMenu,
)
from city_drive_rl.ui.renderer import Camera, Renderer, create_renderer

__all__ = [
    # Renderer
    "Renderer",
    "Camera",
    "create_renderer",
    # Menus
    "Menu",
    "MenuItem",
    "MainMenu",
    "ModeSelectMenu",
    "SeedEntryMenu",
    "SettingsMenu",
    "PauseMenu",
    "ResultsMenu",
    "MenuManager",
]
