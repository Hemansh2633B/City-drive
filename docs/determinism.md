# Determinism

## What is guaranteed

Given the **same seed, configuration and dependency versions**, on the
same machine:

1. **Track generation** is reproducible — the same seed (int or str)
   yields the same centerline, checkpoints, spawn grid and racing line.
   Generation retries after validation failures are themselves seeded
   (`DeterministicRNG(seed, sequence=attempt)`), so retry outcomes are
   reproducible too.
2. **Spawn pose and initial vehicle state** are identical across runs.
3. **Physics** uses a fixed timestep (`game.fixed_dt`) with a fixed
   substep count; with identical inputs the state trajectories match
   exactly (tests assert bitwise equality of positions/velocities across
   repeated runs).
4. **String seeds** are hashed with FNV-1a (not Python's per-process
   salted `hash()`), so `"experiment-a"` maps to the same numeric seed in
   every process and interpreter run.
5. **Unseeded follow-up resets** continue a reproducible sequence: a
   seeded `reset(seed=N)` followed by unseeded `reset()` calls draws the
   same seed sequence in two identically constructed environments.
6. **Race modes** with the same seed produce identical participant
   trajectories for the same number of steps (covered by regression
   tests).  In a time trial a car's trajectory and finishing time do not
   depend on how many other cars take part.
7. **Random baselines** (`--agent random` in `city-drive-train` and
   `city-drive-eval`) sample their actions from the run's seed.

## What is *not* guaranteed

- **Across different machines or library versions**: floating-point
  results can differ across CPU architectures, NumPy/Gymnasium versions
  or BLAS builds.  Bit-for-bit reproducibility is only claimed within a
  fixed environment.
- **Across different configurations**: changing `fixed_dt`,
  `physics_substeps`, vehicle preset, theme, or the `dynamics`,
  `observation_version` or `reward_version` settings changes the
  results.
- **Across releases**: a release may change behaviour.
  `TrainingConfig.legacy()` reproduces 0.1.0 (a test replays
  trajectories recorded with that release).
- **Wall-clock timing**: the interactive shell renders as fast as the
  display allows, but simulation steps remain fixed-timestep.

## How to verify

```bash
pytest tests/test_determinism.py tests/test_training_focus.py -v
```

Key tests:

- same-seed track equality across generator instances,
- same-seed env reset equality (centerline + spawn),
- full race trajectory equality over 500 steps,
- RNG state save/restore, stream independence,
- string-seed stability (also across processes).

## Practical advice

- Record `info["seed"]` (or the telemetry replay) with every result.
- Prefer string seeds for human-readable experiment labels — they are
  hashed deterministically.
- Pin dependency versions in long-running studies if you need to
  reproduce results months later.
