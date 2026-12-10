"""Command line: ``python -m shoplearn {train, evaluate, compare}``.

Exit codes: 0 success, 1 a checkpoint that cannot be read or written, 2 a wrong or missing
argument (including a resume whose settings do not match the checkpoint). Every failure prints
one line on standard error and no traceback.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Sequence
from typing import Any, NoReturn

import numpy as np

from lab08_core import (
    compare_strategies,
    greedy_policy,
    legal_mask,
    run_value_iteration,
    score_policy,
)
from shoplearn import checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import (
    DEFAULT_ALPHA,
    DEFAULT_EPSILON,
    DEFAULT_HALF_LIFE,
    GAMMA,
    Settings,
    new_state,
    train,
)

EXIT_CHECKPOINT = 1
EXIT_USAGE = 2


class UsageError(Exception):
    """A wrong argument that argparse itself cannot see (e.g. a resume mismatch)."""


class _Parser(argparse.ArgumentParser):
    """argparse with a one-line error message instead of the usage block."""

    def error(self, message: str) -> NoReturn:
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message} (see --help)\n")


# --- argument types: each raises ArgumentTypeError with the allowed range ---------------------

def _integer(text: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None


def _number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def int_at_least(low: int):
    """Argument type: an integer ``>= low``."""
    def parse(text: str) -> int:
        value = _integer(text)
        if value < low:
            raise argparse.ArgumentTypeError(f"must be an integer >= {low}, got {value}")
        return value
    return parse


def alpha_type(text: str) -> float:
    """Argument type for ``--alpha``: a number in (0, 1]."""
    value = _number(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def half_life_type(text: str) -> float:
    """Argument type for ``--half-life``: a number > 0, ``inf`` allowed."""
    value = _number(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0 (or inf), got {text}")
    return value


def epsilon_type(text: str) -> float:
    """Argument type for ``--epsilon``: a number in [0, 1]."""
    value = _number(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """The parser of the whole program."""
    parser = _Parser(prog="shoplearn", description="Q-learning for the Lab 07 shop, with "
                     "checkpoints that resume exactly where training stopped.")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    t = sub.add_parser("train", help="train (or resume) and write a checkpoint")
    t.add_argument("--fee", type=int_at_least(0), required=True, help="delivery fee, >= 0")
    t.add_argument("--days", type=int_at_least(1), required=True,
                   help="days to train in this run, >= 1")
    t.add_argument("--seed", type=int_at_least(0), required=True, help="seed of the run, >= 0")
    t.add_argument("--out", required=True, help="checkpoint file to write")
    t.add_argument("--resume", metavar="FILE", help="checkpoint to continue from")
    t.add_argument("--alpha", type=alpha_type,
                   help=f"first step size in (0, 1] (default {DEFAULT_ALPHA})")
    t.add_argument("--half-life", type=half_life_type,
                   help="step-size half-life in visits, > 0 or inf "
                   f"(default {DEFAULT_HALF_LIFE:g})")
    t.add_argument("--epsilon", type=epsilon_type,
                   help=f"exploration in [0, 1] (default {DEFAULT_EPSILON})")

    e = sub.add_parser("evaluate", help="score the greedy policy of a checkpoint")
    e.add_argument("file", metavar="FILE", help="checkpoint to evaluate")

    c = sub.add_parser("compare", help="run the three routes of Lab 07")
    c.add_argument("--fee", type=int_at_least(0), required=True, help="delivery fee, >= 0")
    c.add_argument("--days", type=int_at_least(1), required=True,
                   help="days of Q-learning per seed, >= 1")
    c.add_argument("--n-seeds", type=int_at_least(2), required=True,
                   help="number of seeds 0..K-1, >= 2")
    return parser


# --- commands ---------------------------------------------------------------------------------

def cmd_train(args: argparse.Namespace) -> dict[str, Any]:
    """Train from scratch or resume; everything is checked before ``--out`` is written."""
    if args.resume is None:
        state = new_state(Settings(
            fee=args.fee, seed=args.seed,
            alpha=DEFAULT_ALPHA if args.alpha is None else args.alpha,
            half_life=DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            epsilon=DEFAULT_EPSILON if args.epsilon is None else args.epsilon))
    else:
        state = checkpoint.load(args.resume)
        saved = state.settings
        given = {"fee": args.fee, "seed": args.seed, "alpha": args.alpha,
                 "half-life": args.half_life, "epsilon": args.epsilon}
        stored = {"fee": saved.fee, "seed": saved.seed, "alpha": saved.alpha,
                  "half-life": saved.half_life, "epsilon": saved.epsilon}
        wrong = [f"--{k} {given[k]:g} (checkpoint has {stored[k]:g})"
                 for k in given if given[k] is not None and given[k] != stored[k]]
        if wrong:
            raise UsageError("resume settings do not match the checkpoint: " + ", ".join(wrong))
    state = train(state, args.days)
    checkpoint.save(state, args.out)
    return {"out": args.out, "days_trained": state.days_trained}


def q_sha256(q: np.ndarray) -> str:
    """The fingerprint of a Q table that the contract defines."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def cmd_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """Score the greedy policy of a checkpoint against value iteration."""
    state = checkpoint.load(args.file)
    s = state.settings
    params = s.params
    policy = greedy_policy(state.q, legal_mask(params))
    score = score_policy(params, policy, s.gamma)
    optimum = run_value_iteration(params, s.gamma, bellman_backup).score
    return {
        "days_trained": state.days_trained, "fee": s.fee, "seed": s.seed,
        "alpha": s.alpha, "half_life": checkpoint.encode_float(s.half_life),
        "epsilon": s.epsilon, "gamma": s.gamma,
        "score": score, "optimum": optimum, "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(state.q),
    }


def cmd_compare(args: argparse.Namespace) -> dict[str, Any]:
    """The three routes of Lab 07, Q-learning with ``--days`` days, seeds ``0..K-1``."""
    params = Settings(fee=args.fee, seed=0).params
    result = compare_strategies(params, GAMMA, backup=bellman_backup,
                                choose_action=epsilon_greedy, update=q_update,
                                q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    return {"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
            "optimum": result.optimum, "routes": result.rows()}


COMMANDS = {"train": cmd_train, "evaluate": cmd_evaluate, "compare": cmd_compare}


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; return the exit code. Never lets a traceback reach the user."""
    args = build_parser().parse_args(argv)
    try:
        result = COMMANDS[args.command](args)
    except UsageError as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except checkpoint.CheckpointError as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
        return EXIT_CHECKPOINT
    except OSError as exc:
        print(f"shoplearn: error: cannot write {getattr(exc, 'filename', '') or 'file'}: "
              f"{exc.strerror or exc}", file=sys.stderr)
        return EXIT_CHECKPOINT
    except KeyboardInterrupt:
        print("shoplearn: interrupted; nothing was written", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - the contract forbids tracebacks
        print(f"shoplearn: internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    if args.command == "train":
        print(f"trained {result['days_trained']} days in total; wrote {result['out']}",
              file=sys.stderr)
    else:
        print(json.dumps(result))
    return 0
