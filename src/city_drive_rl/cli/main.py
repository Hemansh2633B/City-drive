"""
Top-level CLI dispatcher (``city-drive``).

Routes subcommands to the dedicated entry points::

    city-drive train [...]    # PPO / random-baseline training
    city-drive eval  [...]    # policy evaluation
    city-drive view  [...]    # watch an agent drive (gym viewer, render extra)
    city-drive game  [...]    # interactive racing shell (render extra)
    city-drive test  [...]    # run the pytest suite (dev install required)

Arguments after the subcommand are forwarded unchanged, so
``city-drive train --seed 42`` is equivalent to ``city-drive-train --seed 42``.
"""

from __future__ import annotations

import sys

__all__ = ["main"]

_COMMANDS = ("train", "eval", "view", "game", "test")


def main(argv: list[str] | None = None) -> int:
    """Dispatch a subcommand; ``argv`` defaults to ``sys.argv[1:]``."""
    args = list(sys.argv[1:] if argv is None else argv)
    command = args[0] if args else "train"
    remaining = args[1:]

    if command in ("-h", "--help", "help"):
        print(
            "usage: city-drive {train|eval|view|test} [options]\n\n"
            "  train   Train a PPO policy (requires the 'rl' extra)\n"
            "  eval    Evaluate a policy on benchmark seeds\n"
            "  view    Watch a policy drive in a pygame window (requires 'render')\n"
            "  game    Interactive racing shell: menus, races, replays (requires 'render')\n"
            "  test    Run the test suite (requires the 'dev' extra)\n"
        )
        return 0
    if command not in _COMMANDS:
        print(
            f"Unknown command {command!r}. Expected one of {list(_COMMANDS)}.",
            file=sys.stderr,
        )
        return 2

    if command == "train":
        from city_drive_rl.cli.train import main as train_main

        train_main(remaining)
        return 0
    if command == "eval":
        from city_drive_rl.cli.evaluate import main as eval_main

        return eval_main(remaining) or 0
    if command == "view":
        from city_drive_rl.cli.viewer import main as view_main

        return view_main(remaining)
    if command == "game":
        from city_drive_rl.game import main as game_main

        return game_main(remaining)
    # test
    try:
        import pytest
    except ImportError:
        print(
            "city-drive test requires pytest. Install it with: "
            "python -m pip install 'city-drive-rl[dev]'",
            file=sys.stderr,
        )
        return 1
    return pytest.main(["tests/", *remaining])


if __name__ == "__main__":
    sys.exit(main())
