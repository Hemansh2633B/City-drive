# Installation

## Requirements

- Python 3.10 or newer
- NumPy, Gymnasium, PyYAML (installed automatically)

## Install from a source checkout

```bash
git clone https://github.com/Hemansh2633B/City-drive.git
cd City-drive
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .
```

## Optional extras

| Extra | Installs | Enables |
| --- | --- | --- |
| `rl` | Stable-Baselines3 | `city-drive-train` PPO training, model evaluation |
| `render` | pygame-ce | interactive shell, live viewer, env rendering |
| `tensorboard` | TensorBoard | training curves via `--tensorboard` |
| `dev` | pytest, pytest-cov, ruff, build, twine | test suite, linting, distribution builds |
| `full` | all of the above | everything |

```bash
python -m pip install -e '.[rl]'
python -m pip install -e '.[render]'
python -m pip install -e '.[full]'
```

## Building distributions locally

```bash
python -m pip install build twine
python -m build            # writes dist/*.whl and dist/*.tar.gz
python -m twine check dist/*
```

Nothing is uploaded; publishing is a separate, manual step outside this
repository's normal workflow.

## Verifying an install

```bash
python -c "import city_drive_rl, gymnasium as gym; print(gym.spec(city_drive_rl.ENV_ID))"
city-drive --help
pytest                      # from a source checkout with the dev extra
```
