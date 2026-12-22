"""QUBO formulation (Section IV-D): objective, constraints and penalty terms."""
import dataclasses

import numpy as np
import pytest

from arbq.planning import select_variables
from arbq.solvers import bit_table, solve_exact

from conftest import random_instance


def test_empty_allocation_has_zero_profit_and_is_feasible(instance):
    x0 = np.zeros(instance.n)
    assert instance.f(x0)[0] == 0.0
    assert instance.feasible(x0)[0]


def test_qubo_energy_equals_formula(instance):
    """E(x) = -f(x) + P_oh * sum one-hot pairs + sum_active alpha*A*(u.x/C)^2 (Eq. 11)."""
    X = bit_table(instance.n)
    A = instance.A
    routes = np.array([v[0] for v in instance.vars])
    oh = np.array([sum(x[a] * x[b] for a in range(instance.n) for b in range(a + 1, instance.n)
                       if routes[a] == routes[b]) for x in X])
    bal = sum(instance.alpha * A * ((X @ instance.usage[c]) / instance.caps[c]) ** 2
              for c in np.flatnonzero(instance.active))
    expected = -instance.f(X) + 2 * A * oh + bal
    np.testing.assert_allclose(instance.energy(X), expected, atol=1e-9)


def test_one_hot_penalty_is_exact(instance):
    """Dropping a duplicated size of a route always lowers the energy (P_oh = 2A > any profit),
    so no QUBO minimum selects two sizes of one route."""
    X = bit_table(instance.n)
    E = instance.energy(X)
    index = {tuple(x): k for k, x in enumerate(X)}
    routes = np.array([v[0] for v in instance.vars])
    checked = 0
    for s_idx, x in enumerate(X):
        for k in np.flatnonzero(x):
            if x[routes == routes[k]].sum() > 1:
                y = x.copy()
                y[k] = 0
                assert E[index[tuple(y)]] < E[s_idx]
                checked += 1
    assert checked > 0
    ground = X[np.argmin(E)]
    assert all(ground[routes == r].sum() <= 1 for r in set(routes))


def test_one_hot_violation_is_infeasible(instance):
    x = np.zeros(instance.n, dtype=int)
    x[0] = x[1] = 1  # both sizes of route 0
    assert not instance.feasible(x)[0]


def test_balance_constraint_detected():
    inst = random_instance(tight=True, seed=3)
    X = bit_table(inst.n)
    over = (X @ inst.usage.T > inst.caps).any(1)
    assert not inst.feasible(X[over]).any()


def test_alpha_only_changes_penalty(instance):
    X = bit_table(instance.n)
    e1 = instance.energy(X)
    e2 = dataclasses.replace(instance, alpha=2 * instance.alpha).energy(X)
    no_pen = ~(X @ instance.usage[instance.active].T > 0).any(1)
    np.testing.assert_allclose(e1[no_pen], e2[no_pen])


def test_decode_returns_size_per_route(instance):
    x = np.zeros(instance.n, dtype=int)
    x[1] = 1  # route 0, size 1
    alloc = instance.decode(x)
    assert alloc[0] == 1 and (alloc[1:] == -1).all()


@pytest.mark.parametrize("n", [6, 8, 10, 12, 14, 16])
def test_benchmark_sizes(n):
    cnt = np.arange(18, dtype=float).reshape(6, 3)
    v = select_variables(n, cnt)
    assert len(v) == n
    assert len(set(v)) == n


def test_exact_is_optimal_over_feasible_set(instance):
    X = bit_table(instance.n)
    feas = instance.feasible(X)
    best = instance.f(X[feas]).max()
    assert solve_exact(instance).f == pytest.approx(best)
