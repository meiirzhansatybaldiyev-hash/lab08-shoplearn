"""The three learning functions of Lab 07: one value-iteration backup, epsilon-greedy, Q-learning.

The signatures are the ones ``lab08_core`` expects (``BackupFn``, ``ChooseFn``, ``UpdateFn``).
An order that does not fit on the shelf is marked ``False`` in ``mask``; it is never chosen and
never used as a bootstrap target.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray, v: np.ndarray,
                   gamma: float) -> np.ndarray:
    """One-step lookahead ``q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2]``.

    Args:
        p_next: Transition table of shape ``(actions, states, states)``.
        reward: Expected rewards of shape ``(states, actions)``.
        mask: ``True`` where the order fits, shape ``(states, actions)``.
        v: Current state values, shape ``(states,)``.
        gamma: Discount factor.

    Returns:
        ``q`` of shape ``(states, actions)``, ``-inf`` on orders that do not fit.
    """
    expected_next = np.einsum("ast,t->sa", p_next, v)
    q = reward + gamma * expected_next
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability ``epsilon`` a uniformly random legal order, otherwise the best one.

    Exactly one ``rng.random()`` call per decision, plus one ``rng.integers`` call when
    exploring, so a seeded ``rng`` gives the same choices every time. Ties among the best
    orders go to the smaller order (as in ``greedy_policy``).
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(legal[rng.integers(len(legal))])
    return int(legal[np.argmax(q[state, legal])])


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """Move ``q[state, action]`` a fraction ``alpha`` towards ``reward + gamma * max_a' q``.

    The maximum runs over the legal orders of ``next_state`` only. Changes ``q`` in place and
    touches no other entry.
    """
    best_next = float(np.max(q[next_state][mask[next_state]]))
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
