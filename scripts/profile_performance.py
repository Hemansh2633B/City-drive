"""
Measure simulator performance and write the numbers as JSON.

Only public APIs that exist since 0.1.0 are used, so the same script can
produce before/after comparisons::

    python scripts/profile_performance.py --output perf.json

Numbers are wall-clock measurements and depend on the machine; compare runs
from the same host only.  See ``docs/performance.md``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import resource
import statistics
import sys
import time
import tracemalloc

import numpy as np

import city_drive_rl
from city_drive_rl import RacingEnv, TrainingConfig
from city_drive_rl.core.config import load_config
from city_drive_rl.core.physics import PhysicsWorld, RigidBody
from city_drive_rl.core.random import DeterministicRNG
from city_drive_rl.track.generator import TrackGenerator, TrackGeneratorConfig


def _median_time(func, repeat: int) -> float:
    samples = []
    for i in range(repeat):
        start = time.perf_counter()
        func(i)
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def bench_track_generation(n: int) -> float:
    generator = TrackGenerator(TrackGeneratorConfig())
    return _median_time(lambda i: generator.generate(seed=i), n) * 1000.0


def bench_init(n: int) -> float:
    return _median_time(lambda i: RacingEnv(), n) * 1000.0


def bench_reset(n: int, **config) -> float:
    env = RacingEnv(TrainingConfig(**config))
    env.reset(seed=0)
    result = _median_time(lambda i: env.reset(seed=i), n) * 1000.0
    env.close()
    return result


def _actions(n: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    actions = np.zeros((n, 3), dtype=np.float32)
    actions[:, 0] = np.repeat(rng.uniform(-0.3, 0.3, n // 20 + 1), 20)[:n]
    actions[:, 1] = 0.6
    return actions


def bench_steps(n: int, **config) -> float:
    env = RacingEnv(TrainingConfig(**config))
    env.reset(seed=1)
    actions = _actions(n)
    episode = 1
    elapsed = 0.0
    for i in range(n):
        start = time.perf_counter()
        _, _, terminated, truncated, _ = env.step(actions[i])
        elapsed += time.perf_counter() - start
        if terminated or truncated:
            episode += 1
            env.reset(seed=episode)
    env.close()
    return n / elapsed


def bench_raycast(n: int) -> float:
    """Microseconds per ray against 8 static boxes (collision-world raycast)."""
    world = PhysicsWorld(load_config(), DeterministicRNG(0))
    for k in range(8):
        angle = k * np.pi / 4
        body = RigidBody(mass=0.0, width=2.0, height=2.0)
        body.position = np.array([20 * np.cos(angle), 20 * np.sin(angle)])
        world.add_body(body)
    origin = np.zeros(2)
    directions = [np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 16)]
    start = time.perf_counter()
    for i in range(n):
        world.raycast(origin, directions[i % 16], 50.0)
    return (time.perf_counter() - start) / n * 1e6


def bench_collision(n: int) -> float:
    """Microseconds per world step with 6 overlapping dynamic bodies."""
    world = PhysicsWorld(load_config(), DeterministicRNG(0))
    bodies = []
    for k in range(6):
        body = RigidBody(mass=1200.0, width=4.5, height=2.0)
        body.position = np.array([k * 3.0, (k % 2) * 1.0])
        world.add_body(body)
        bodies.append(body)
    start = time.perf_counter()
    for _ in range(n):
        world.step(1.0 / 60.0)
    return (time.perf_counter() - start) / n * 1e6


def bench_memory(steps: int) -> dict:
    tracemalloc.start()
    env = RacingEnv()
    env.reset(seed=0)
    for action in _actions(steps):
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            env.reset(seed=0)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    env.close()
    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "tracemalloc_peak_mb": round(peak / 1e6, 3),
        "process_peak_rss_mb": round(peak_rss_kb / 1024, 1),
    }


def bench_multi_env(num_envs: int, steps: int) -> dict:
    import gymnasium as gym

    results = {}
    for name, factory in (
        ("sync", gym.vector.SyncVectorEnv),
        ("async", gym.vector.AsyncVectorEnv),
    ):
        envs = factory(
            [lambda: gym.make(city_drive_rl.ENV_ID) for _ in range(num_envs)]
        )
        envs.reset(seed=0)
        actions = np.tile(np.array([0.0, 0.6, 0.0], np.float32), (num_envs, 1))
        start = time.perf_counter()
        for _ in range(steps):
            envs.step(actions)
        results[name] = round(num_envs * steps / (time.perf_counter() - start), 1)
        envs.close()
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--output", default=None, help="JSON output path")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--repeat", type=int, default=3, help="Runs; best is reported")
    args = parser.parse_args(argv)

    def best(func, higher_is_better: bool):
        values = [func() for _ in range(args.repeat)]
        return round(max(values) if higher_is_better else min(values), 3)

    report = {
        "version": importlib.metadata.version("city-drive-rl"),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "steps_per_second_vector": best(lambda: bench_steps(args.steps), True),
        "steps_per_second_combined": best(
            lambda: bench_steps(args.steps // 4, observation_mode="combined"), True
        ),
        "env_init_ms": best(lambda: bench_init(30), False),
        "reset_ms": best(lambda: bench_reset(30), False),
        "track_generation_ms": best(lambda: bench_track_generation(30), False),
        "raycast_us": best(lambda: bench_raycast(3000), False),
        "collision_world_step_us": best(lambda: bench_collision(300), False),
        "memory": bench_memory(3000),
        "vector_env_4_steps_per_second": bench_multi_env(4, 1500),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as stream:
            stream.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
