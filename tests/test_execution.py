"""Execution simulator: book walking (Eq. 1), IOC limits, unmatched legs, depletion, balances."""
import numpy as np
import pytest

from arbq.config import CFG
from arbq.execution import (ExecState, available_depth, can_afford, decision_edge, execute_route,
                            observed_edges, walk, walk_offsets)
from arbq.market import generate_day


@pytest.fixture(scope="module")
def day():
    return generate_day(3)


def test_walk_average_price():
    off = np.array([1.0, 2.0, 3.0])
    depth = np.array([1.0, 1.0, 1.0])
    filled, avg, last = walk(off, depth, 1.5)
    assert filled == pytest.approx(1.5)
    assert avg == pytest.approx((1.0 * 1 + 2.0 * 0.5) / 1.5)
    assert last == 1


def test_walk_respects_limit_partial_fill():
    off = np.array([1.0, 2.0, 3.0])
    depth = np.array([0.5, 0.5, 0.5])
    filled, avg, _ = walk(off, depth, 1.2, max_off=2.0)
    assert filled == pytest.approx(1.0)  # third level is beyond the limit
    assert avg == pytest.approx(1.5)


def test_vectorized_walk_matches_scalar(day):
    t = 5000
    off_v, _ = walk_offsets(0.3, np.array([day.top_ask[1, t]]), np.array([day.half_spread[1, t]]),
                            np.array([day.step[1, t]]))
    k = np.arange(CFG.market.levels)
    off = day.half_spread[1, t] + k * day.step[1, t]
    _, avg, _ = walk(off.astype(float), available_depth(float(day.top_ask[1, t]), 0.0), 0.3)
    assert off_v[0] == pytest.approx(avg, rel=1e-5)


def test_edge_is_concave_in_size(day):
    """Larger trades on the same route never have a better edge (Section II-A)."""
    e = [observed_edges(day, (0, 2), q) for q in (0.05, 0.15, 0.30)]
    assert (e[0] >= e[1] - 1e-6).all() and (e[1] >= e[2] - 1e-6).all()


def test_edge_formula_eq1(day):
    t, (i, j), q = 7000, (1, 0), 0.05
    f = np.asarray(CFG.execution.taker_fee_bps) / 1e4
    k = np.arange(CFG.market.levels)
    _, oa, _ = walk(day.half_spread[i, t] + k * day.step[i, t], available_depth(float(day.top_ask[i, t]), 0), q)
    _, ob, _ = walk(day.half_spread[j, t] + k * day.step[j, t], available_depth(float(day.top_bid[j, t]), 0), q)
    a = day.mid[i, t] * (1 + oa / 1e4)
    b = day.mid[j, t] * (1 - ob / 1e4)
    pi = q * (b * (1 - f[j]) - a * (1 + f[i]))
    assert observed_edges(day, (i, j), q)[t] == pytest.approx(pi / (q * day.mid[i, t]) * 1e4, rel=1e-4)


def test_depletion_decays_with_half_life():
    s = ExecState.initial()
    s.consume(0, 0, 10.0, 1.0)
    hl = CFG.execution.depletion_half_life_s
    assert s.depleted(0, 0, 10.0 + hl) == pytest.approx(0.5)
    assert s.depleted(0, 0, 10.0 + 2 * hl) == pytest.approx(0.25)


def test_depletion_removes_top_levels():
    d = available_depth(1.0, 1.1)
    assert d[0] == 0.0
    assert d[1] == pytest.approx(1.25 - 0.1)


def test_trade_conserves_btc_and_matches_cash(day):
    """After closing any unmatched leg, total BTC is unchanged and PnL equals the cash change."""
    state = ExecState.initial()
    t0 = day.start
    for t in range(t0, t0 + 20000, 37):
        for route in ((0, 1), (2, 0), (1, 2)):
            edge, lim = decision_edge(day, t, *route, 0.15, state)
            if lim is None:
                continue
            cash, btc = state.cash.sum(), state.btc.sum()
            tr = execute_route(day, t, *route, 0.15, lim, state)
            assert state.btc.sum() == pytest.approx(btc, abs=1e-9)
            assert state.cash.sum() - cash == pytest.approx(tr.pnl, abs=1e-6)
            assert tr.filled_buy <= 0.15 + 1e-12 and tr.filled_sell <= 0.15 + 1e-12
            assert tr.unmatched == (abs(tr.filled_buy - tr.filled_sell) > 1e-12)


def test_fees_make_zero_spread_trade_lose(day):
    """Buying and selling on the same mid loses at least both taker fees."""
    f = np.asarray(CFG.execution.taker_fee_bps)
    e = observed_edges(day, (0, 1), 0.05)
    gross = (day.mid[1] - day.mid[0]) / day.mid[0] * 1e4
    assert (e <= gross - f[0] - f[1] * 0.99 + 1e-6).all()


def test_can_afford_checks_balances():
    s = ExecState.initial()
    assert can_afford(s, 0, 1, 0.15, (60000.0, 60000.0))
    s.btc[1] = 0.1
    assert not can_afford(s, 0, 1, 0.15, (60000.0, 60000.0))
