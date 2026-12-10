"""The part that remembers: sessions, checkpoints and the run_q_learning reference."""

import json
import math

import numpy as np
import pytest

import lab08_core as core
from shoplearn import checkpoint
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import Settings, new_state, train


def reference_q(settings: Settings, days: int) -> np.ndarray:
    """The table ``run_q_learning`` builds, taken from its final greedy-policy input."""
    captured = {}

    def spy_update(q, *args):
        q_update(q, *args)
        captured["q"] = q

    core.run_q_learning(settings.params, settings.gamma, days, settings.seed, epsilon_greedy,
                        spy_update, settings.alpha, settings.half_life, settings.epsilon)
    return captured["q"]


@pytest.mark.parametrize("settings", [
    Settings(fee=200, seed=0),
    Settings(fee=0, seed=7, alpha=0.3, half_life=math.inf, epsilon=0.5),
    Settings(fee=50, seed=3, alpha=1.0, half_life=10.0, epsilon=0.0),
])
def test_one_session_equals_run_q_learning(settings):
    q = train(new_state(settings), 750).q
    assert np.array_equal(q, reference_q(settings, 750))


@pytest.mark.parametrize("split", [1, 99, 100, 101, 250, 499])
def test_two_sessions_equal_one_bit_for_bit(split, tmp_path):
    settings = Settings(fee=200, seed=1)
    once = train(new_state(settings), 500)
    path = tmp_path / "ck.json"
    checkpoint.save(train(new_state(settings), split), path)
    twice = train(checkpoint.load(path), 500 - split)
    assert twice.days_trained == 500
    assert twice.q.tobytes() == once.q.tobytes()
    assert np.array_equal(twice.visits, once.visits)
    assert twice.env_state == once.env_state


def test_many_sessions_through_files(tmp_path):
    settings = Settings(fee=100, seed=4)
    path = tmp_path / "ck.json"
    checkpoint.save(new_state(settings), path)
    for days in (3, 97, 1, 200, 99):
        checkpoint.save(train(checkpoint.load(path), days), path)
    assert checkpoint.load(path).q.tobytes() == train(new_state(settings), 400).q.tobytes()


def test_resume_does_not_replay(monkeypatch, tmp_path):
    """Resuming B days must step the shop B times, not A + B."""
    settings = Settings(fee=200, seed=2)
    path = tmp_path / "ck.json"
    checkpoint.save(train(new_state(settings), 300), path)
    steps = []
    original = core.InventoryEnv.step
    monkeypatch.setattr(core.InventoryEnv, "step",
                        lambda self, a: steps.append(a) or original(self, a))
    train(checkpoint.load(path), 20)
    assert len(steps) == 20


def test_train_does_not_change_its_input():
    state = new_state(Settings(fee=0, seed=0))
    before = state.q.copy()
    train(state, 50)
    assert np.array_equal(state.q, before, equal_nan=True)


def test_checkpoint_round_trip_is_exact(tmp_path):
    state = train(new_state(Settings(fee=30, seed=9, half_life=math.inf)), 333)
    path = tmp_path / "ck.json"
    checkpoint.save(state, path)
    back = checkpoint.load(path)
    assert back.q.tobytes() == state.q.tobytes()
    assert back.settings == state.settings
    assert back.agent_rng_state == state.agent_rng_state


def test_checkpoint_is_strict_json(tmp_path):
    path = tmp_path / "ck.json"
    checkpoint.save(train(new_state(Settings(fee=0, seed=0, half_life=math.inf)), 10), path)
    json.loads(path.read_text(), parse_constant=lambda c: pytest.fail(f"non-JSON {c}"))
