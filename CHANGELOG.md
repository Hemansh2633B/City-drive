# Changelog

## 0.2.0

Changes since 0.1.0.  The default simulation behaves differently, so a
given seed no longer produces 0.1.0's trajectories, observations or
rewards.  `TrainingConfig.legacy()` (or `--dynamics legacy` on the
command line) reproduces 0.1.0 exactly for the single-car environment;
a golden test recorded from the 0.1.0 release enforces this.

### Migrating from 0.1.0

- **Models trained on 0.1.0:** evaluate and resume them with
  `--dynamics legacy`, or build the environment with
  `TrainingConfig.legacy()`.
- **Comparing results:** v2 and legacy rewards are not comparable.
- **Using `Vehicle` directly:** it now defaults to the v2 physics; pass
  `dynamics="legacy"` for the old model.  Build its body with
  `create_vehicle_body(config, dynamics)`.
- **Race modes** are now time trials.  `RaceModeConfig(time_trial=False)`
  gives wheel-to-wheel racing.
- **Race modes, NPC drivers and collisions** have no legacy mode.
- **Starting grid:** slot 0 (the training car) is unchanged; slots 1-4
  (used in wheel-to-wheel racing) moved (see below).
- **RNG snapshots** saved by 0.1.0 still load.

### Added

- v2 vehicle physics (`city_drive_rl.vehicles.dynamics`), a two-axle
  tyre model, now the default.  `DYNAMICS_VERSION = 2`.
- `TrainingConfig` fields `dynamics`, `reward_version`,
  `observation_version` and `vehicle_preset`, the
  `TrainingConfig.legacy()` factory and `info["dynamics"]`.
- v2-only `VehicleConfig` fields: `wheelbase`, `cg_height`, `drive_bias`,
  `brake_bias_offset`, `tire_mu`, `load_sensitivity`, `steering_time`,
  `rear_grip_bias`, `traction_control`, `stability_assist`.
- `Vehicle.set_input(..., reverse=True)` (v2) and
  `create_vehicle_body()`.
- `RaceModeConfig.time_trial` and `PhysicsWorld(body_contacts=...)`.
- Evaluation reports each completed run's `finish_time` and the mean and
  best finish times.
- `city_drive_rl.track.geometry.TrackGeometry`: arc-length projection,
  curvature, speed limits and road-edge ray distances.
- `--dynamics {v2,legacy}` on `city-drive-train`, `-eval` and `-view`.
  Training records it in `run_config.json`; `--resume` and
  `city-drive-eval` warn when the model was trained under the other one.
- Evaluation output records `end_reason`, `dynamics` and `vehicle`.
- `scripts/profile_performance.py` and `docs/performance.md`.

### Changed

- **Observations (v2):** sensor rays measure the distance to the road
  edges; the racing-line features look ahead of the car and give the
  fastest safe speed; checkpoint progress counts within the current lap.
- **Rewards (v2):** progress is distance gained along the track, paid
  only on the road; the speed bonus is per second; "wrong way" means
  moving against the track.
- **Race modes** run as time trials by default: every car drives the same
  track from the same spot with no contact, no per-car performance spread
  and no catch-up, drivers ignore each other, and cars are ranked by time
  to the finish.
- **Presets (v2):** speedster has half traction control, gripper sends
  40 % of engine force to the front, drift_king has no traction control,
  and rookie is front-wheel drive.
- **Starting grid** (wheel-to-wheel): slots 1-4 follow the centerline
  6 m apart, so cars no longer start overlapping.
- **NPC drivers** were rewritten: racing-line pursuit, speed planning,
  counter-steering, reversing out when stuck and, wheel-to-wheel,
  overtaking, defending and following.

### Fixed

In v2 (legacy keeps the 0.1.0 behaviour):

- Sensor rays always read 1.0, because the track has no walls.
- Driving off the road still earned progress reward.
- The checkpoint progress observation exceeded 1 after the first lap.
- Left and right steering behaved differently.
- The racing-line observation jumped from checkpoint to checkpoint.
- A stationary car could pivot on the spot.
- Cars barely turned at speed.
- Collision boxes were turned 90 degrees from the car.
- Missing a checkpoint ended the episode as "wrong way" while the car was
  still driving forward.

In both modes:

- AI-vs-AI never drove the first car.
- A single contact counted as a collision on every physics substep.
- Collision response ignored spin and could add energy.
- Finished cars' positions fell back to grid order.
- `Track.from_dict` left segment boundaries at zero.
- RNG snapshots lost a buffered 32-bit draw.
- `--agent random` runs were not reproducible from `--seed`.
- `city-drive-eval --vehicle` was ignored.
- The training window (`env.render()`) was mirrored top to bottom
  compared with the game window, and its header covered the top of the
  track.
- The game's hitbox overlay was drawn across the cars.
- `city-drive --help` did not list `game`.

### Packaging and CI

- Source distributions include the test data and `scripts/`.
- Workflows request read-only repository access; CI also lints
  `scripts/`.
- The publish workflows stop early, with a clear message, when the
  version is already on the index.
