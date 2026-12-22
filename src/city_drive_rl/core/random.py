"""
Deterministic random number generation.

Provides seed-based deterministic random number generation whose state can be
serialized and restored for exact replay.  All randomness used by the
simulation should flow through these generators so that a seed fully
determines an episode.

Determinism guarantees
----------------------
* The same seed (int, :class:`str`, or :class:`bytes`) always produces the
  same sequence of values *on the same NumPy/PCG64 implementation*.
* Named streams created by :class:`SeededRandomStreams` are independent of
  each other and are derived deterministically from the master seed using a
  stable hash (not Python's per-process salted ``hash()``).
* Cross-platform bit-for-bit reproducibility is **not** guaranteed; it
  depends on the NumPy bit-generator implementation.

The module never reads from or advances Python's global ``random`` module or
``numpy.random`` global state, except when ``seed=None`` is passed, in which
case system entropy (``os.urandom``) is used to create a non-deterministic
seed without touching any global generator state.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

__all__ = [
    "DeterministicRNG",
    "SeededRandomStreams",
    "create_rng",
    "seed_from_string",
]

SeedType = int | str | bytes


class DeterministicRNG:
    """
    Deterministic random number generator based on NumPy's PCG64.

    Features:

    * The same seed always produces the same sequence.
    * State can be serialized (:meth:`get_state`) and restored
      (:meth:`set_state`) for replays.
    * Independent streams can be created via the ``sequence`` parameter.
    * Exposes a subset of the NumPy ``Generator`` interface
      (:meth:`random`, :meth:`integers`, :meth:`normal`, ...).

    Parameters
    ----------
    seed:
        Seed value.  ``int`` is used directly, :class:`str` is hashed with
        FNV-1a, and :class:`bytes` are interpreted as a little-endian
        integer (first 16 bytes).  ``None`` draws 16 bytes of system
        entropy (non-deterministic).
    sequence:
        Sequence number mixed into the seed so that different sequences
        with the same seed are independent.  Defaults to ``0``.
    """

    def __init__(self, seed: SeedType | None = None, sequence: int = 0) -> None:
        if seed is None:
            seed = int.from_bytes(os.urandom(16), "little")
        elif isinstance(seed, str):
            seed = self._hash_string(seed)
        elif isinstance(seed, (bytes, bytearray)):
            seed = int.from_bytes(bytes(seed[:16]), "little")
        elif isinstance(seed, (bool, np.bool_)):
            raise TypeError("Boolean values are not valid seeds; pass an int, str, or bytes.")
        elif isinstance(seed, (np.integer,)):
            seed = int(seed)
        elif not isinstance(seed, int):
            raise TypeError(
                f"Seed must be an int, str, bytes, or None, got {type(seed).__name__}."
            )

        if not isinstance(sequence, (int, np.integer)) or isinstance(sequence, (bool, np.bool_)):
            raise TypeError(f"sequence must be an int, got {type(sequence).__name__}.")
        sequence = int(sequence)

        # Mix seed and sequence so streams with different sequences are
        # independent even when they share a seed.
        combined_seed = (seed ^ ((sequence + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF

        self._state = np.random.PCG64(seed=combined_seed)
        self._bit_generator = np.random.Generator(self._state)
        self._initial_seed = seed
        self._sequence = sequence

    @staticmethod
    def _hash_string(s: str) -> int:
        """Hash a string to a 64-bit integer using FNV-1a (stable across processes)."""
        hash_val = 0xCBF29CE484222325  # FNV offset basis
        for byte in s.encode("utf-8"):
            hash_val ^= byte
            hash_val *= 0x100000001B3  # FNV prime
            hash_val &= 0xFFFFFFFFFFFFFFFF
        return hash_val

    @property
    def seed(self) -> int:
        """The initial (integer) seed this generator was created with."""
        return self._initial_seed

    @property
    def sequence(self) -> int:
        """The sequence number of this generator."""
        return self._sequence

    def get_state(self) -> dict[str, Any]:
        """
        Return a JSON-serializable snapshot of the generator state.

        The snapshot contains the PCG64 ``state`` and ``inc`` values (as
        strings to survive JSON round-trips), the half-used 32-bit draw
        (``has_uint32``/``uinteger``), and the seed and sequence.
        """
        state = self._state.state
        inner_state = state["state"]
        return {
            "state": str(inner_state["state"]),
            "inc": str(inner_state["inc"]),
            "has_uint32": int(state["has_uint32"]),
            "uinteger": int(state["uinteger"]),
            "seed": self._initial_seed,
            "sequence": self._sequence,
        }

    def set_state(self, state_dict: dict[str, Any]) -> None:
        """
        Restore a snapshot produced by :meth:`get_state` (snapshots from
        0.1.0, which lack the 32-bit buffer, are accepted).

        Raises
        ------
        KeyError, ValueError
            If the snapshot is missing required keys or holds invalid
            values.
        """
        try:
            self._initial_seed = state_dict["seed"]
            self._sequence = state_dict["sequence"]
            inner_state = {
                "state": int(state_dict["state"]),
                "inc": int(state_dict["inc"]),
            }
            has_uint32 = int(state_dict.get("has_uint32", 0))
            uinteger = int(state_dict.get("uinteger", 0))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Invalid RNG state snapshot: expected keys 'state', 'inc', "
                "'seed', 'sequence' with integer-compatible values."
            ) from exc
        new_state = {
            "bit_generator": "PCG64",
            "state": inner_state,
            "has_uint32": has_uint32,
            "uinteger": uinteger,
        }
        self._state = np.random.PCG64()
        self._state.state = new_state
        self._bit_generator = np.random.Generator(self._state)

    def advance(self, steps: int) -> None:
        """Advance the generator by ``steps`` draws (jump ahead)."""
        if steps < 0:
            raise ValueError("steps must be non-negative")
        for _ in range(steps):
            self._bit_generator.random()

    # ------------------------------------------------------------------
    # NumPy-compatible sampling interface
    # ------------------------------------------------------------------
    def random(self) -> float:
        """Return a float in ``[0, 1)``."""
        return float(self._bit_generator.random())

    def random_raw(self) -> int:
        """Return a raw 64-bit unsigned integer."""
        return int(self._bit_generator.integers(0, 2**64, dtype=np.uint64))

    def integers(
        self,
        low: int,
        high: int | None = None,
        size: int | tuple | None = None,
        dtype: Any = np.int64,
    ) -> np.ndarray:
        """Return random integers in ``[low, high)`` (NumPy semantics)."""
        return self._bit_generator.integers(low, high, size, dtype)

    def choice(
        self,
        a: int | np.ndarray,
        size: int | tuple | None = None,
        replace: bool = True,
        p: np.ndarray | None = None,
    ) -> np.ndarray:
        """Random sample from an array or range."""
        return self._bit_generator.choice(a, size, replace, p)

    def normal(
        self, loc: float = 0.0, scale: float = 1.0, size: int | tuple | None = None
    ) -> np.ndarray:
        """Return samples from a normal distribution."""
        return self._bit_generator.normal(loc, scale, size)

    def uniform(
        self, low: float = 0.0, high: float = 1.0, size: int | tuple | None = None
    ) -> np.ndarray:
        """Return samples from a uniform distribution over ``[low, high)``."""
        return self._bit_generator.uniform(low, high, size)

    def shuffle(self, arr: np.ndarray) -> None:
        """Shuffle an array in place."""
        self._bit_generator.shuffle(arr)

    def permutation(self, x: int | np.ndarray) -> np.ndarray:
        """Return a shuffled copy of an array, or a permuted range."""
        return self._bit_generator.permutation(x)

    def beta(
        self, a: float, b: float, size: int | tuple | None = None
    ) -> np.ndarray:
        """Return samples from a beta distribution."""
        return self._bit_generator.beta(a, b, size)

    def gamma(
        self, shape: float, scale: float = 1.0, size: int | tuple | None = None
    ) -> np.ndarray:
        """Return samples from a gamma distribution."""
        return self._bit_generator.gamma(shape, scale, size)

    def exponential(
        self, scale: float = 1.0, size: int | tuple | None = None
    ) -> np.ndarray:
        """Return samples from an exponential distribution."""
        return self._bit_generator.exponential(scale, size)

    def dirichlet(
        self, alpha: np.ndarray, size: int | tuple | None = None
    ) -> np.ndarray:
        """Return samples from a Dirichlet distribution."""
        return self._bit_generator.dirichlet(alpha, size)

    def multinomial(
        self, n: int, pvals: np.ndarray, size: int | tuple | None = None
    ) -> np.ndarray:
        """Return samples from a multinomial distribution."""
        return self._bit_generator.multinomial(n, pvals, size)


class SeededRandomStreams:
    """
    Manages multiple independent random streams derived from one master seed.

    Named streams (e.g. ``"track"``, ``"physics"``, ``"vehicle"``) are
    derived deterministically from the master seed, so systems that draw
    from different streams cannot perturb each other's sequences.  Stream
    names are hashed with a stable FNV-1a hash, so the mapping from name to
    stream does not change between processes (Python's ``hash()`` is salted
    per process and must not be used here).

    Parameters
    ----------
    master_seed:
        Master seed (int, str, or bytes) from which all streams are
        derived.
    """

    def __init__(self, master_seed: SeedType) -> None:
        self._master_seed: SeedType = master_seed
        self._streams: dict[str, DeterministicRNG] = {}
        self._master_rng = DeterministicRNG(master_seed)
        self._master_state: dict[str, Any] | None = None

    @property
    def master_seed(self) -> SeedType:
        """The master seed these streams were created from."""
        return self._master_seed

    def get_stream(self, name: str) -> DeterministicRNG:
        """
        Get (or lazily create) the named stream.

        The first access to a name draws a fresh seed from the master RNG,
        so the *order* in which names are first requested is part of the
        determinism contract: request streams in the same order to reproduce
        a run.  Already-created streams are returned as-is, keeping their
        own independent state.
        """
        if not isinstance(name, str) or not name:
            raise ValueError("Stream name must be a non-empty string.")
        if name not in self._streams:
            stream_seed = self._master_rng.random_raw()
            # Stable per-name sequence number (FNV-1a), never Python hash().
            seq = DeterministicRNG._hash_string(name) % 10000
            self._streams[name] = DeterministicRNG(stream_seed, sequence=seq)
        return self._streams[name]

    def get_state(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the master and all streams."""
        return {
            "master_seed": self._master_seed,
            "master_rng": self._master_rng.get_state(),
            "streams": {name: rng.get_state() for name, rng in self._streams.items()},
        }

    def set_state(self, state_dict: dict[str, Any]) -> None:
        """
        Restore all streams from a :meth:`get_state` snapshot.

        Raises
        ------
        ValueError
            If the snapshot is malformed.
        """
        try:
            self._master_seed = state_dict["master_seed"]
            master_state = state_dict["master_rng"]
            streams_state = state_dict["streams"]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "Invalid random-streams snapshot: expected keys "
                "'master_seed', 'master_rng', 'streams'."
            ) from exc
        if not isinstance(streams_state, dict):
            raise ValueError("Invalid random-streams snapshot: 'streams' must be a mapping.")

        self._master_rng = DeterministicRNG(0)
        self._master_rng.set_state(master_state)
        self._streams = {}
        for name, stream_state in streams_state.items():
            rng = DeterministicRNG(0)
            rng.set_state(stream_state)
            self._streams[name] = rng


def create_rng(seed: SeedType | None = None) -> DeterministicRNG:
    """Create a :class:`DeterministicRNG` (convenience factory)."""
    return DeterministicRNG(seed)


def seed_from_string(s: str) -> int:
    """Convert a string to a deterministic 64-bit integer seed (FNV-1a)."""
    if not isinstance(s, str):
        raise TypeError(f"Expected str, got {type(s).__name__}.")
    return DeterministicRNG._hash_string(s)
