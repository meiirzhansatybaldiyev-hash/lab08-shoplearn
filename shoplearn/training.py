"""Q-learning that can stop and continue: the loop of ``run_q_learning``, cut into sessions.

``run_q_learning`` in ``lab08_core`` keeps everything it needs in local variables, so it can only
run from day 0 to the end. Here the same variables live in a ``TrainingState``:

* the table ``q`` and the visit counts (they set the step size of the next update),
* the shop: stock on the shelf, day of the 100-day episode and its demand generator
  (``InventoryEnv.get_state``),
* the agent's own exploration generator,
* the settings and the number of days already trained.

``train`` advances a state by some days with exactly the statements of ``run_q_learning``, so
training A days and then B days gives the same table, bit for bit, as A + B days at once.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95
DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


@dataclass(frozen=True)
class Settings:
    """Everything that fixes a training run apart from its length."""

    fee: int
    seed: int
    alpha: float = DEFAULT_ALPHA
    half_life: float = DEFAULT_HALF_LIFE
    epsilon: float = DEFAULT_EPSILON
    gamma: float = GAMMA

    def __post_init__(self) -> None:
        """Reject settings that ``run_q_learning`` or the contract would not accept."""
        if self.fee < 0:
            raise ValueError("fee must be an integer >= 0")
        if self.seed < 0:
            raise ValueError("seed must be an integer >= 0")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if math.isnan(self.half_life) or self.half_life <= 0:
            raise ValueError("half-life must be > 0 (inf allowed)")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        if not 0.0 <= self.gamma < 1.0:
            raise ValueError("gamma must be in [0, 1)")

    @property
    def params(self) -> ShopParams:
        """The shop these settings train in (the default shop with this delivery fee)."""
        return ShopParams(order_fixed_cost=self.fee)


@dataclass(frozen=True)
class TrainingState:
    """A learner between two sessions. ``q`` holds ``-inf`` on orders that do not fit."""

    settings: Settings
    days_trained: int
    q: np.ndarray
    visits: np.ndarray
    env_state: dict[str, Any]
    agent_rng_state: dict[str, Any]


def new_state(settings: Settings) -> TrainingState:
    """Day 0 of a run: what ``run_q_learning`` sets up before its loop."""
    params = settings.params
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    env.reset(seed=env_seed)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    return TrainingState(settings, 0, q, np.zeros(mask.shape), env.get_state(),
                         agent_rng.bit_generator.state)


def train(state: TrainingState, days: int) -> TrainingState:
    """Continue ``state`` for ``days`` more days and return the new state.

    The body of the loop is that of ``run_q_learning``. ``state`` itself is not changed.
    """
    if days < 1:
        raise ValueError("days must be at least 1")
    s = state.settings
    params = s.params
    mask = legal_mask(params)
    env = InventoryEnv(params)
    env.set_state(state.env_state)
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = state.agent_rng_state
    q, visits = state.q.copy(), state.visits.copy()
    stock = env.get_state()["stock"]
    for _ in range(days):
        action = int(epsilon_greedy(q, stock, s.epsilon, mask, agent_rng))
        next_stock, reward, terminated, truncated, _ = env.step(action)
        step = s.alpha / (1.0 + visits[stock, action] / s.half_life)
        visits[stock, action] += 1
        q_update(q, stock, action, reward, next_stock, step, s.gamma, mask)
        stock = next_stock
        if terminated or truncated:
            stock, _ = env.reset()  # seed=None keeps the demand stream going
    return replace(state, days_trained=state.days_trained + days, q=q, visits=visits,
                   env_state=env.get_state(), agent_rng_state=agent_rng.bit_generator.state)
