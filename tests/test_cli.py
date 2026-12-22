"""CLI argument parsing, dispatchers and short evaluation runs."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from city_drive_rl.ai.heuristic import CheckpointHeuristicAgent
from city_drive_rl.ai.training_env import ObservationMode, RacingEnv
from city_drive_rl.cli import evaluate as evaluate_cli
from city_drive_rl.cli import main as main_cli
from city_drive_rl.cli import train as train_cli
from city_drive_rl.cli import viewer as viewer_cli


# --------------------------------------------------------------------------
# train
# --------------------------------------------------------------------------
def test_train_parse_args_defaults():
    args = train_cli.parse_args([])
    assert args.agent == "ppo"
    assert args.seed == "12345"
    assert args.timesteps == 250_000
    assert args.obs_mode == "vector"
    assert args.action_mode == "continuous"
    assert args.device == "auto"


def test_train_parse_args_overrides():
    args = train_cli.parse_args(
        ["--agent", "ppo", "--seed", "7", "--timesteps", "500",
         "--obs-mode", "sensor", "--no-curriculum", "--device", "cpu"]
    )
    assert args.agent == "ppo"
    assert args.seed == "7"
    assert args.timesteps == 500
    assert args.obs_mode == "sensor"
    assert args.no_curriculum is True
    assert args.device == "cpu"


def test_train_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc:
        train_cli.parse_args(["--help"])
    assert exc.value.code == 0
    assert "PPO" in capsys.readouterr().out


def test_training_config_builds_from_args():
    config = train_cli.create_training_config(
        train_cli.parse_args(["--obs-mode", "combined", "--theme", "snow",
                              "--no-curriculum"])
    )
    assert config.observation_mode is ObservationMode.COMBINED
    assert config.track_theme == "snow"
    assert config.curriculum["enabled"] is False


@pytest.mark.parametrize("dynamics", ["v2", "legacy"])
def test_dynamics_flag_selects_physics_reward_and_observations(dynamics):
    config = train_cli.create_training_config(train_cli.parse_args(["--dynamics", dynamics]))
    assert (config.dynamics, config.reward_version, config.observation_version) == (dynamics,) * 3
    assert viewer_cli.parse_args(["--dynamics", dynamics]).dynamics == dynamics


def test_recorded_dynamics_reads_the_run_next_to_a_checkpoint(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    checkpoint = tmp_path / "checkpoints" / "city_drive_ppo_10_steps.zip"
    assert train_cli.recorded_dynamics(str(checkpoint)) is None
    # 0.1.0 runs did not record it.
    (tmp_path / "run_config.json").write_text(json.dumps({"seed": "1"}))
    assert train_cli.recorded_dynamics(str(checkpoint)) == "legacy"
    (tmp_path / "run_config.json").write_text(json.dumps({"dynamics": "v2"}))
    assert train_cli.recorded_dynamics(str(tmp_path / "final_model.zip")) == "v2"


@pytest.mark.parametrize("dynamics", ["v2", "legacy"])
def test_eval_warns_when_dynamics_differ_from_training(tmp_path, monkeypatch, capsys, dynamics):
    (tmp_path / "run_config.json").write_text(json.dumps({"seed": "1"}))  # a 0.1.0 run
    monkeypatch.setattr(
        evaluate_cli, "create_agent",
        lambda name, env: evaluate_cli.RandomAgent(env.action_space),
    )
    evaluate_cli.main([
        "--agent", str(tmp_path / "final_model.zip"), "--dynamics", dynamics,
        "--seeds", "1", "--max-steps", "5", "--output", str(tmp_path / "out"),
    ])
    warned = "was trained with --dynamics legacy" in capsys.readouterr().out
    assert warned == (dynamics == "v2")


def test_random_training_baseline_is_reproducible(tmp_path):
    def rewards(name):
        train_cli.main(["--agent", "random", "--seed", "3", "--timesteps", "150",
                        "--max-steps", "150", "--output", str(tmp_path / name)])
        return (tmp_path / name / "metrics.csv").read_text()

    assert rewards("a") == rewards("b")


# --------------------------------------------------------------------------
# evaluate
# --------------------------------------------------------------------------
def test_evaluate_parse_args_defaults():
    args = evaluate_cli.parse_args([])
    assert args.agent == "random"
    assert args.num_seeds == 10
    assert args.max_steps == 10000
    # Image observations are not supported and must not be offered.
    assert "image" not in (args.obs_mode,)


def test_evaluate_heuristic_run_writes_results(tmp_path):
    exit_code = evaluate_cli.main(
        [
            "--agent", "heuristic",
            "--seeds", "42",
            "--episodes-per-seed", "1",
            "--max-steps", "25",
            "--output", str(tmp_path / "eval-out"),
        ]
    )
    assert exit_code == 0
    summary = json.loads((tmp_path / "eval-out" / "evaluation.json").read_text())
    assert summary["num_episodes"] == 1
    assert 0.0 <= summary["completion_rate"] <= 1.0
    assert "win_rate" not in summary
    assert summary["best_finish_time"] is None
    assert (tmp_path / "eval-out" / "evaluation.csv").is_file()


def test_evaluate_options_reach_the_environment(tmp_path):
    def run(name, *options):
        out = tmp_path / name
        assert evaluate_cli.main(
            ["--agent", "random", "--seeds", "42", "--max-steps", "200",
             "--output", str(out), *options]
        ) == 0
        return json.loads((out / "evaluation.json").read_text())

    default = run("default")
    again = run("again")
    legacy = run("legacy", "--dynamics", "legacy")
    speedster = run("speedster", "--vehicle", "speedster")

    assert (default["dynamics"], default["vehicle"]) == ("v2", "balanced")
    assert (legacy["dynamics"], speedster["vehicle"]) == ("legacy", "speedster")
    # Random episodes are reproducible, and each option changes the drive.
    assert again["results"] == default["results"]
    assert legacy["results"][0]["reward"] != default["results"][0]["reward"]
    assert speedster["results"][0]["reward"] != default["results"][0]["reward"]
    result = default["results"][0]
    assert result["step_limit_reached"] or result["end_reason"]
    assert "end_reason" in (tmp_path / "default" / "evaluation.csv").read_text().splitlines()[0]


def test_evaluate_invalid_budget_exits():
    with pytest.raises(SystemExit):
        evaluate_cli.main(["--max-steps", "0"])
    with pytest.raises(SystemExit):
        evaluate_cli.main(["--episodes-per-seed", "0"])


def test_random_agent_matches_action_space():
    env = RacingEnv()
    try:
        agent = evaluate_cli.RandomAgent(env.action_space)
        action = agent.act(np.zeros(80, dtype=np.float32))
        assert env.action_space.contains(action)
    finally:
        env.close()


# --------------------------------------------------------------------------
# heuristic agent
# --------------------------------------------------------------------------
def test_heuristic_agent_shapes():
    import gymnasium as gym

    continuous = CheckpointHeuristicAgent(
        gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32),
        ObservationMode.VECTOR,
    )
    obs = np.zeros(80, dtype=np.float32)
    obs[16] = 1.0  # gate fully to the right
    action = continuous.act(obs)
    assert action.shape == (3,)
    assert -1.0 <= action[0] <= 1.0
    assert 0.0 <= action[1] <= 1.0
    assert 0.0 <= action[2] <= 1.0

    discrete = CheckpointHeuristicAgent(
        gym.spaces.Discrete(5), ObservationMode.VECTOR
    )
    action = discrete.act(obs)
    assert action in (0, 1, 2, 3, 4)


# --------------------------------------------------------------------------
# viewer
# --------------------------------------------------------------------------
def test_viewer_parse_args_defaults():
    args = viewer_cli.parse_args([])
    assert args.agent == "heuristic"
    assert args.max_steps == 0
    assert args.obs_mode == "vector"


def test_viewer_rejects_negative_budget(capsys):
    exit_code = viewer_cli.main(["--max-steps", "-5"])
    assert exit_code == 2
    assert "max-steps" in capsys.readouterr().err


@pytest.mark.skipif(
    __import__("importlib.util", fromlist=["find_spec"]).find_spec("pygame") is None,
    reason="pygame not installed (render extra)",
)
def test_viewer_runs_when_render_extra_available(tmp_path, monkeypatch):
    # Headless-friendly video backend for CI sandboxes.
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    exit_code = viewer_cli.main(["--max-steps", "3", "--seed", "1"])
    assert exit_code == 0


# --------------------------------------------------------------------------
# dispatcher
# --------------------------------------------------------------------------
def test_dispatcher_help_and_unknown_commands(capsys):
    assert main_cli.main(["help"]) == 0
    out = capsys.readouterr().out
    assert "train" in out and "eval" in out and "view" in out

    assert main_cli.main(["definitely-not-a-command"]) == 2
    err = capsys.readouterr().err
    assert "Unknown command" in err


def test_dispatcher_forwards_train_help():
    with pytest.raises(SystemExit) as exc:
        main_cli.main(["train", "--help"])
    assert exc.value.code == 0


def test_game_entry_without_render_extra_is_actionable(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    A core-only install gets an actionable install hint from
    ``city-drive-game`` instead of a raw ModuleNotFoundError traceback.
    """
    monkeypatch.delitem(sys.modules, "city_drive_rl.game", raising=False)
    monkeypatch.setitem(sys.modules, "pygame", None)

    code = main_cli.game_main([])

    captured = capsys.readouterr()
    assert code == 1
    assert "city-drive-rl[render]" in captured.err
    assert "Traceback" not in captured.err
