# Performance

## Measuring

```bash
python scripts/profile_performance.py --output perf.json
```

The script uses only APIs that exist since 0.1.0, so it can compare
releases.  Timings depend on the machine: compare runs from one host only.

## 0.1.0 compared with the current code

Measured back to back on 2026-12-21: 2 vCPUs, Linux, Python 3.11.2,
NumPy 2.4.6, Gymnasium 1.4.0.  0.1.0 is the PyPI release; the current
code runs with its default (v2) settings.  Each figure is the best of
three runs.

| Measurement | 0.1.0 | Current |
| --- | --- | --- |
| Environment steps/s, `vector` | 2857 | 3411 |
| Environment steps/s, `combined` | 2234 | 2283 |
| 4 environments, `SyncVectorEnv` steps/s | 2464 | 2719 |
| 4 environments, `AsyncVectorEnv` steps/s | 2312 | 2605 |
| 5-car AI race steps/s, wheel-to-wheel | 87 | 499 |
| 5-car AI race steps/s, time trial | — | 865 |
| World step, 6 overlapping bodies (µs) | 6264 | 4134 |
| Reset (ms) | 10.4 | 10.3 |
| Track generation (ms) | 9.6 | 9.2 |
| Peak traced memory, 3000 steps (MB) | 0.90 | 1.31 |

The wheel-to-wheel figures are not like for like: in 0.1.0 the cars
started overlapping, so far more time went into collision handling.  Time
trials (the default) skip contact and traffic handling.  Differences
of around 10 % are within run-to-run noise on this machine.

## v2 and legacy settings

On the current code, same machine:

| Steps/s | v2 | legacy |
| --- | --- | --- |
| `vector` | 3404 | 3925 |
| `combined` | 2304 | 3551 |

v2 costs more per step, mainly because its sensor rays measure the road
edges.  Training that does not need the sensor block can use `vector`
observations.
