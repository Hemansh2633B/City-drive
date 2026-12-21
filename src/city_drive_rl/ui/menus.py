"""
Menu System

Main menu, mode selection, settings, and other UI screens.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pygame

from city_drive_rl.ui.renderer import Renderer

__all__ = [
    "MenuItem",
    "Menu",
    "MainMenu",
    "ModeSelectMenu",
    "SeedEntryMenu",
    "SettingsMenu",
    "PauseMenu",
    "ResultsMenu",
    "MenuManager",
]


@dataclass
class MenuItem:
    """A single menu item."""
    text: str
    action: str | None = None
    callback: Callable | None = None
    enabled: bool = True
    value: Any = None


class Menu:
    """Base menu class."""

    def __init__(self, renderer: Renderer, title: str):
        self.renderer = renderer
        self.title = title
        self.items: list[MenuItem] = []
        self.selected_index = 0
        self.visible = True
        self.parent: Menu | None = None

    def add_item(self, text: str, action: str = None, callback: Callable = None,
                 enabled: bool = True, value: Any = None) -> None:
        """Add a menu item."""
        self.items.append(MenuItem(text, action, callback, enabled, value))

    def handle_event(self, event: pygame.event.Event) -> str | None:
        """Handle input events. Returns action string."""
        if not self.visible:
            return None

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_UP:
                self._move_selection(-1)
            elif event.key == pygame.K_DOWN:
                self._move_selection(1)
            elif event.key == pygame.K_RETURN or event.key == pygame.K_SPACE:
                return self._activate_selected()
            elif event.key == pygame.K_ESCAPE:
                return "back"

        return None

    def _move_selection(self, direction: int) -> None:
        """Move selection up/down, skipping disabled items."""
        if not self.items:
            return

        original = self.selected_index
        while True:
            self.selected_index = (self.selected_index + direction) % len(self.items)
            if self.items[self.selected_index].enabled:
                break
            if self.selected_index == original:
                break  # All items disabled

    def _activate_selected(self) -> str | None:
        """Activate the currently selected item."""
        if not self.items or self.selected_index >= len(self.items):
            return None

        item = self.items[self.selected_index]
        if not item.enabled:
            return None

        if item.callback:
            return item.callback()
        return item.action

    def render(self) -> None:
        """Render the menu."""
        if not self.visible:
            return

        screen = self.renderer.screen
        width = self.renderer.width
        height = self.renderer.height

        # Semi-transparent background
        overlay = pygame.Surface((width, height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 200))
        screen.blit(overlay, (0, 0))

        # Title
        title_surf = self.renderer.font_large.render(self.title, True, (255, 255, 255))
        title_rect = title_surf.get_rect(center=(width // 2, 80))
        screen.blit(title_surf, title_rect)

        # Menu items
        start_y = 180
        spacing = 50

        for i, item in enumerate(self.items):
            color = (255, 255, 255) if item.enabled else (100, 100, 100)

            if i == self.selected_index:
                # Highlighted
                text = f"> {item.text} <"
                color = (255, 255, 0)
            else:
                text = f"  {item.text}  "

            text_surf = self.renderer.font_medium.render(text, True, color)
            text_rect = text_surf.get_rect(center=(width // 2, start_y + i * spacing))
            screen.blit(text_surf, text_rect)

    def set_visible(self, visible: bool) -> None:
        """Show/hide menu."""
        self.visible = visible
        if visible:
            self.selected_index = 0


class MainMenu(Menu):
    """Main menu."""

    def __init__(self, renderer: Renderer):
        super().__init__(renderer, "CITY DRIVE  /  AI TRAINING")
        self.add_item("Train Agent", "mode_training")
        self.add_item("Settings", "settings")
        self.add_item("Quit", "quit")


class ModeSelectMenu(Menu):
    """Single-agent training entry point."""

    def __init__(self, renderer: Renderer):
        super().__init__(renderer, "AI TRAINING")
        self.add_item("Train Agent", "mode_training")
        self.add_item("Back", "back")


class SeedEntryMenu(Menu):
    """Seed entry menu."""

    def __init__(self, renderer: Renderer, on_seed_entered: Callable[[str], None]):
        super().__init__(renderer, "ENTER SEED")
        self.on_seed_entered = on_seed_entered
        self.input_text = ""
        self.input_active = True

        self.add_item("Random Seed", "random_seed")
        self.add_item("Daily Seed", "daily_seed")
        self.add_item("Back", "back")

    def handle_event(self, event: pygame.event.Event) -> str | None:
        if not self.visible:
            return None

        if self.input_active:
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RETURN:
                    if self.input_text:
                        self.on_seed_entered(self.input_text)
                        self.input_text = ""
                    return "seed_entered"
                elif event.key == pygame.K_BACKSPACE:
                    self.input_text = self.input_text[:-1]
                elif event.key == pygame.K_ESCAPE:
                    self.input_active = False
                else:
                    # Only allow alphanumeric and some special chars
                    if event.unicode.isprintable() and len(self.input_text) < 50:
                        self.input_text += event.unicode
            return None

        # Normal menu navigation
        result = super().handle_event(event)

        if result == "random_seed":
            import numpy as np
            seed = str(np.random.randint(0, 2**31 - 1))
            self.on_seed_entered(seed)
            return "seed_entered"
        elif result == "daily_seed":
            from datetime import date
            today = date.today()
            seed = f"daily-{today.year}{today.month:02d}{today.day:02d}"
            self.on_seed_entered(seed)
            return "seed_entered"
        return result

    def render(self) -> None:
        super().render()

        if self.input_active:
            screen = self.renderer.screen
            width = self.renderer.width

            # Input box
            box_rect = pygame.Rect(width // 2 - 200, 120, 400, 40)
            pygame.draw.rect(screen, (50, 50, 60), box_rect)
            pygame.draw.rect(screen, (255, 255, 0), box_rect, 2)

            # Input text with cursor
            cursor = "|" if (pygame.time.get_ticks() // 500) % 2 == 0 else ""
            display_text = self.input_text + cursor
            text_surf = self.renderer.font_medium.render(display_text, True, (255, 255, 255))
            text_rect = text_surf.get_rect(midleft=(box_rect.left + 10, box_rect.centery))
            screen.blit(text_surf, text_rect)

            # Hint
            hint = self.renderer.font_small.render("Type seed and press ENTER, or select option below", True, (150, 150, 150))
            hint_rect = hint.get_rect(center=(width // 2, 175))
            screen.blit(hint, hint_rect)


class SettingsMenu(Menu):
    """Settings menu."""

    def __init__(self, renderer: Renderer, config: dict[str, Any]):
        super().__init__(renderer, "SETTINGS")
        self.config = config
        self._build_items()

    def _build_items(self) -> None:
        """Build items from the live renderer flags (toggles apply instantly)."""
        self.items.clear()
        renderer = self.renderer
        race_cfg = self.config.setdefault("race", {})
        self.add_item(
            f"Show Minimap: {'On' if renderer.show_minimap else 'Off'}",
            callback=self._toggle_minimap,
        )
        self.add_item(
            f"Show Racing Line: {'On' if renderer.show_racing_line else 'Off'}",
            callback=self._toggle_racing_line,
        )
        self.add_item(
            f"Show Checkpoints: {'On' if renderer.show_checkpoints else 'Off'}",
            callback=self._toggle_checkpoints,
        )
        self.add_item(
            f"Show Hitboxes: {'On' if renderer.show_hitboxes else 'Off'}",
            callback=self._toggle_hitboxes,
        )
        self.add_item(
            f"Debug Overlay: {'On' if renderer.show_debug_overlay else 'Off'}",
            callback=self._toggle_debug,
        )
        self.add_item(
            f"Race Catch-up: {'On' if race_cfg.get('catchup_enabled', False) else 'Off'}",
            callback=self._toggle_catchup,
        )
        self.add_item("Back", "back")

    def _toggle_minimap(self) -> str:
        self.renderer.show_minimap = not self.renderer.show_minimap
        self._build_items()
        return "settings_changed"

    def _toggle_racing_line(self) -> str:
        self.renderer.show_racing_line = not self.renderer.show_racing_line
        self._build_items()
        return "settings_changed"

    def _toggle_checkpoints(self) -> str:
        self.renderer.show_checkpoints = not self.renderer.show_checkpoints
        self._build_items()
        return "settings_changed"

    def _toggle_hitboxes(self) -> str:
        self.renderer.show_hitboxes = not self.renderer.show_hitboxes
        self._build_items()
        return "settings_changed"

    def _toggle_debug(self) -> str:
        self.renderer.show_debug_overlay = not self.renderer.show_debug_overlay
        self._build_items()
        return "settings_changed"

    def _toggle_catchup(self) -> str:
        race_cfg = self.config.setdefault("race", {})
        race_cfg["catchup_enabled"] = not race_cfg.get("catchup_enabled", False)
        self._build_items()
        return "settings_changed"


class PauseMenu(Menu):
    """Pause menu during race."""

    def __init__(self, renderer: Renderer):
        super().__init__(renderer, "PAUSED")
        self.add_item("Resume", "resume")
        self.add_item("Restart Race", "restart")
        self.add_item("Settings", "settings")
        self.add_item("Quit to Menu", "quit")


class ResultsMenu(Menu):
    """Race results screen."""

    def __init__(self, renderer: Renderer, results: dict[str, Any]):
        super().__init__(renderer, "RACE RESULTS")
        self.results = results
        self._build_items()

    def _build_items(self) -> None:
        self.items.clear()

        # Winner
        if self.results.get('winner'):
            winner = self.results['winner']
            self.add_item(f"WINNER: {winner['name']} - {winner['total_time']:.2f}s", enabled=False)

        self.add_item("", enabled=False)  # Spacer

        # Standings
        for i, p in enumerate(self.results.get('standings', [])):
            status = "FINISHED" if p['state'] == 'finished' else ("DNF" if p['state'] == 'dnf' else "RACING")
            time_str = f"{p['race_time']:.2f}s" if p['state'] == 'finished' else ""
            best_lap = f"Best: {p['best_lap_time']:.2f}s" if p['best_lap_time'] > 0 else ""
            self.add_item(f"{i+1}. {p['name']} - {status} {time_str} {best_lap}", enabled=False)

        self.add_item("", enabled=False)
        self.add_item("Race Again", "restart")
        self.add_item("Main Menu", "main_menu")


class MenuManager:
    """Manages menu stack and transitions."""

    def __init__(self, renderer: Renderer, config: dict[str, Any]):
        self.renderer = renderer
        self.config = config
        self.menu_stack: list[Menu] = []
        self.current_menu: Menu | None = None

        # Create menus
        self.main_menu = MainMenu(renderer)
        self.seed_menu = SeedEntryMenu(renderer, self._on_seed_entered)
        self.settings_menu = SettingsMenu(renderer, config)
        self.pause_menu = PauseMenu(renderer)

        self._push_menu(self.main_menu)

        # Callbacks
        self.on_mode_selected: Callable | None = None
        self.on_seed_entered_callback: Callable | None = None
        self.on_quit: Callable | None = None
        self.on_restart: Callable | None = None
        self.on_resume: Callable | None = None

    def _push_menu(self, menu: Menu) -> None:
        """Push menu onto stack."""
        if self.current_menu:
            self.current_menu.set_visible(False)
        self.menu_stack.append(menu)
        self.current_menu = menu
        self.current_menu.set_visible(True)

    def _pop_menu(self) -> None:
        """Pop current menu."""
        if self.menu_stack:
            self.menu_stack.pop().set_visible(False)
        if self.menu_stack:
            self.current_menu = self.menu_stack[-1]
            self.current_menu.set_visible(True)
        else:
            self.current_menu = None

    def handle_event(self, event: pygame.event.Event) -> str | None:
        """Handle events for current menu."""
        if not self.current_menu:
            return None

        action = self.current_menu.handle_event(event)

        if action:
            return self._handle_action(action)

        return None

    def _handle_action(self, action: str) -> str | None:
        """Handle menu actions."""
        if action == "back":
            self._pop_menu()
            return None

        elif action == "mode_training":
            self._push_menu(self.seed_menu)
            self.seed_menu.input_active = True
            return None

        elif action == "settings":
            self._push_menu(self.settings_menu)
            return None

        elif action == "quit":
            if self.on_quit:
                self.on_quit()
            return "quit"

        elif action == "resume":
            if self.on_resume:
                self.on_resume()
            return "resume"

        elif action == "restart":
            if self.on_restart:
                self.on_restart()
            # Close the results/pause menu that triggered the restart.
            self._pop_menu()
            return "restart"

        elif action == "main_menu":
            self._pop_to_main()
            return None

        elif action == "seed_entered":
            # The race starts now: clear every menu so the player can drive.
            while self.menu_stack:
                self._pop_menu()
            return None

        return action

    def _on_seed_entered(self, seed: str) -> None:
        if self.on_seed_entered_callback:
            self.on_seed_entered_callback(seed)

    def _pop_to_main(self) -> None:
        while len(self.menu_stack) > 1:
            self._pop_menu()

    def show_pause(self) -> None:
        """Show pause menu."""
        self._push_menu(self.pause_menu)

    def hide_pause(self) -> None:
        """Hide pause menu."""
        if self.current_menu == self.pause_menu:
            self._pop_menu()

    def show_results(self, results: dict[str, Any]) -> None:
        """Show results menu."""
        results_menu = ResultsMenu(self.renderer, results)
        self._push_menu(results_menu)

    def render(self) -> None:
        """Render current menu."""
        if self.current_menu:
            self.current_menu.render()

    def is_menu_open(self) -> bool:
        """Check if any menu is open."""
        return self.current_menu is not None and self.current_menu.visible

