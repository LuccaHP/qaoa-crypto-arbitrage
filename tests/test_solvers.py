"""Solvers (Section IV-E): every answer is feasible and the exact solver is the ceiling."""
import numpy as np
import pytest

from arbq.solvers import (bit_table, gap, solve_exact, solve_greedy, solve_qaoa, solve_random,
                          solve_sa)

from conftest import random_instance


@pytest.fixture(params=[0, 1, 2])
def inst(request):
    return random_instance(n_routes=4, seed=request.param)


def test_exact_matches_brute_force(inst):
    X = bit_table(inst.n)
    feas = inst.feasible(X)
    assert solve_exact(inst).f == pytest.approx(inst.f(X[feas]).max())


@pytest.mark.parametrize("solver", [solve_greedy, solve_sa, solve_random])
def test_classical_answers_are_feasible_and_bounded(inst, solver):
    ex = solve_exact(inst)
    sol = solver(inst)
    if sol.feasible:
        assert inst.feasible(sol.x)[0]
        assert sol.f <= ex.f + 1e-9
        assert inst.f(sol.x)[0] == pytest.approx(sol.f)


def test_random_sampler_finds_optimum_when_it_covers_the_space(inst):
    # n = 8: 1024 uniform samples cover 256 states with overwhelming probability
    assert solve_random(inst, shots=1024, seed=0).f == pytest.approx(solve_exact(inst).f)


def test_qaoa_cold_start(inst):
    sol = solve_qaoa(inst, depth=2, seed=0, shots=256)
    ex = solve_exact(inst)
    assert sol.feasible and sol.f <= ex.f + 1e-9
    assert set(sol.info["thetas"]) == {1, 2}
    # grid (144) + COBYLA at each depth (<= 200 each)
    assert 144 < sol.info["n_eval"] <= 144 + 2 * 200
    assert 0.0 <= sol.info["feasible_share"] <= 1.0


def test_qaoa_beats_uniform_distribution(inst):
    """The optimized distribution has more feasible mass than uniform sampling."""
    q = solve_qaoa(inst, depth=3, seed=1, shots=2048)
    r = solve_random(inst, shots=2048, seed=1)
    assert q.info["feasible_share"] > r.info["feasible_share"]


def test_qaoa_warm_start_uses_fewer_evaluations(inst):
    cold = solve_qaoa(inst, depth=3, seed=0, shots=128)
    warm = solve_qaoa(inst, depth=3, seed=0, shots=128, warm_theta=cold.info["theta"])
    assert warm.info["n_eval"] < cold.info["n_eval"]
    assert set(warm.info["thetas"]) == {3}


def test_gap_definition():
    from arbq.solvers import Solution

    assert gap(10.0, Solution(np.zeros(2), True, 9.0)) == pytest.approx(0.1)
    assert gap(10.0, Solution(np.zeros(2), False, 0.0)) == 1.0


def test_sa_is_deterministic_for_seed(inst):
    a, b = solve_sa(inst, seed=5), solve_sa(inst, seed=5)
    assert a.f == b.f and (a.x == b.x).all()
