"""The three Lab 07 functions, against the supplied checks and a few edge cases."""

import numpy as np

import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_supplied_bellman_check():
    core.check_bellman_backup(bellman_backup)


def test_supplied_bellman_check_with_fee():
    core.check_bellman_backup(bellman_backup, core.ShopParams(order_fixed_cost=200))


def test_supplied_q_learning_check():
    core.check_q_learning(epsilon_greedy, q_update)


def test_backup_is_minus_inf_on_orders_that_do_not_fit():
    params = core.ShopParams()
    p_next, reward = core.transition_model(params)
    mask = core.legal_mask(params)
    q = bellman_backup(p_next, reward, mask, np.zeros(params.n_states), 0.95)
    assert np.isneginf(q[~mask]).all()


def test_greedy_ties_go_to_smaller_order():
    mask = core.legal_mask(core.ShopParams())
    q = np.where(mask, 0.0, -np.inf)
    assert epsilon_greedy(q, 4, 0.0, mask, np.random.default_rng(0)) == 0


def test_update_ignores_orders_that_do_not_fit():
    mask = core.legal_mask(core.ShopParams())
    q = np.where(mask, 0.0, -np.inf)
    q_update(q, 0, 0, 10.0, 10, 1.0, 0.9, mask)  # stock 10 allows only order 0
    assert q[0, 0] == 10.0


def test_value_iteration_reaches_optimum_no_worse_than_order_up_to():
    params = core.ShopParams(order_fixed_cost=200)
    vi = core.run_value_iteration(params, 0.95, bellman_backup)
    for level in range(params.n_states):
        policy = core.order_up_to_policy(params, level)
        assert core.score_policy(params, policy, 0.95) <= vi.score + 1e-6
