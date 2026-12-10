"""Write a ``TrainingState`` to a JSON file and read it back, refusing anything damaged.

Format (version 1)::

    {"format": "shoplearn-checkpoint", "version": 1,
     "sha256": "<hash of the canonical JSON of body>",
     "body": {"settings": {...}, "days_trained": int,
              "q": [[float | null, ...], ...],      # null where the order does not fit
              "visits": [[int, ...], ...],
              "env": InventoryEnv.get_state(),
              "agent_rng": Generator.bit_generator.state}}

Python's ``json`` writes a float with its shortest exact representation, so ``q`` comes back
bit for bit. The hash catches a file that was cut short or edited by hand.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, legal_mask
from shoplearn.training import Settings, TrainingState

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that cannot be read: missing, damaged or of an unknown format version."""


def _canonical(body: dict[str, Any]) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def encode_float(x: float) -> float | str:
    """``inf`` as the string ``"inf"`` (strict JSON has no infinity), other floats unchanged."""
    return "inf" if math.isinf(x) else x


def decode_float(x: Any) -> float:
    """Inverse of ``encode_float``; rejects anything that is not a number or ``"inf"``."""
    if x == "inf":
        return math.inf
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"not a number: {x!r}")
    return float(x)


def _to_body(state: TrainingState) -> dict[str, Any]:
    s = state.settings
    return {
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha,
                     "half_life": encode_float(s.half_life), "epsilon": s.epsilon,
                     "gamma": s.gamma},
        "days_trained": state.days_trained,
        "q": [[float(x) if np.isfinite(x) else None for x in row] for row in state.q],
        "visits": [[int(x) for x in row] for row in state.visits],
        "env": state.env_state,
        "agent_rng": state.agent_rng_state,
    }


def _int(x: Any, name: str) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise ValueError(f"{name} must be an integer")
    return x


def _from_body(body: dict[str, Any]) -> TrainingState:
    raw = body["settings"]
    settings = Settings(fee=_int(raw["fee"], "fee"), seed=_int(raw["seed"], "seed"),
                        alpha=decode_float(raw["alpha"]),
                        half_life=decode_float(raw["half_life"]),
                        epsilon=decode_float(raw["epsilon"]), gamma=decode_float(raw["gamma"]))
    days = _int(body["days_trained"], "days_trained")
    if days < 0:
        raise ValueError("days_trained is negative")
    mask = legal_mask(settings.params)
    q = np.array([[-np.inf if x is None else decode_float(x) for x in row] for row in body["q"]],
                 dtype=float)
    visits = np.array([[_int(x, "visits") for x in row] for row in body["visits"]], dtype=float)
    if q.shape != mask.shape or visits.shape != mask.shape:
        raise ValueError(f"q and visits must have shape {mask.shape}")
    if not np.isfinite(q[mask]).all() or np.isfinite(q[~mask]).any():
        raise ValueError("q must be finite exactly on the orders that fit")
    if (visits < 0).any() or visits[~mask].any() or visits.sum() != days:
        raise ValueError("visit counts do not match the days trained")
    env = InventoryEnv(settings.params)
    env.set_state(body["env"])
    if env.get_state()["stock"] is None:
        raise ValueError("the saved shop was never started")
    rng = np.random.default_rng(0)
    rng.bit_generator.state = body["agent_rng"]
    return TrainingState(settings, days, q, visits, env.get_state(), rng.bit_generator.state)


def save(state: TrainingState, path: str | os.PathLike[str]) -> None:
    """Write ``state`` to ``path`` atomically: the file is either the old one or the new one."""
    body = _to_body(state)
    doc = {"format": FORMAT, "version": VERSION,
           "sha256": hashlib.sha256(_canonical(body)).hexdigest(), "body": body}
    target = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=".shoplearn-", suffix=".tmp", dir=target.parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(doc, f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load(path: str | os.PathLike[str]) -> TrainingState:
    """Read a checkpoint written by ``save``.

    Raises:
        CheckpointError: With a one-line reason, for a missing, unreadable, truncated, edited
            or unknown-version file.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint not found: {path}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from None
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        raise CheckpointError(f"checkpoint {path} is damaged (not valid JSON)") from None
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise CheckpointError(f"{path} is not a shoplearn checkpoint")
    if doc.get("version") != VERSION:
        raise CheckpointError(f"checkpoint {path} has format version {doc.get('version')!r}; "
                              f"this program reads version {VERSION}")
    body = doc.get("body")
    try:
        intact = (isinstance(body, dict)
                  and hashlib.sha256(_canonical(body)).hexdigest() == doc.get("sha256"))
    except ValueError:
        intact = False
    if not intact:
        raise CheckpointError(f"checkpoint {path} is damaged (checksum does not match)")
    try:
        return _from_body(body)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CheckpointError(f"checkpoint {path} is damaged: {exc}") from None
