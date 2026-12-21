# Security

## YAML parsing

All configuration files are parsed with **`yaml.safe_load`** (through
`city_drive_rl.core.config.load_config`).  Arbitrary Python object
construction (`yaml.load` with `Loader=Loader`) is never used, so a
malicious YAML file cannot execute code.

## Replay files are trusted input

Replays are JSON documents written by `TelemetryRecorder` and read back
by `ReplayPlayer.load`:

- JSON is parsed with the standard library — **no pickle, no `eval`, no
  code execution paths**.
- Every frame is validated field by field on load; unknown fields,
  missing fields, wrong types or malformed values raise `ValueError`
  with the offending frame index.
- The replay format carries an explicit version tag
  (`city_drive_rl.telemetry.REPLAY_FORMAT_VERSION`) — it is a *format*
  version, not a package release number.

Even so, treat replay files from other people the way you would treat any
untrusted data: they can be huge (memory pressure when loading) or
misleading (forged telemetry).  Load only replays you recorded yourself
or obtained from a source you trust.

## No `sys.path` manipulation

The package never modifies `sys.path`; imports are absolute and resolve
through normal packaging.  A test enforces this.

## Optional dependencies stay optional

Importing `city_drive_rl` (and everything under `core`, `track`,
`vehicles`, `ai`, `modes`, `telemetry`) does not import pygame or
Stable-Baselines3.  The `ui` subpackage and the interactive shell
require the `render` extra; PPO training requires the `rl` extra.  If an
optional feature is used without its extra, the code raises an actionable
error (for example suggesting `pip install 'city-drive-rl[render]'`)
instead of failing with a raw `ImportError` deep in a stack trace.

## Reporting vulnerabilities

Please report security issues privately through the repository's
security contact (GitHub security advisories on
`Hemansh2633B/City-drive`) rather than opening a public issue.
