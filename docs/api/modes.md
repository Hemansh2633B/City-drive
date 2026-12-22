# Modes

Race modes, race management and the episode-loop training helper.

## Time trials

Races are time trials by default: every car drives the same track from the
same spot, cars pass through each other and ignore one another, and each is
timed to the finish.

```python
from city_drive_rl.core.config import load_config
from city_drive_rl.modes.race_modes import AIVsAIMode, RaceMode, RaceModeConfig

config = RaceModeConfig(mode=RaceMode.ONE_V_ONE, seed=42, num_laps=1)
mode = AIVsAIMode(config, load_config(), num_ai=5)
mode.initialize(42)
for _ in range(60 * 300):  # at most five simulated minutes
    mode.step(mode.sim_context.dt)
    if mode.finished:
        break
for p in mode.race_manager.get_race_result().get_standings():
    print(f"{p.position}. {p.name}: {p.race_time:.2f} s ({p.state.value})")
```

Pass `time_trial=False` for wheel-to-wheel racing with contact and a
staggered starting grid.

::: city_drive_rl.modes.race_system

::: city_drive_rl.modes.race_modes

::: city_drive_rl.modes.training_mode
