"""Synthetic order book generator (Section IV-B)."""
import numpy as np
import pytest

from arbq.config import CFG
from arbq.market import generate_day


@pytest.fixture(scope="module")
def day():
    return generate_day(0)


def test_day_is_deterministic(day):
    again = generate_day(0)
    np.testing.assert_array_equal(day.mid, again.mid)
    np.testing.assert_array_equal(day.latency, again.latency)


def test_days_differ():
    assert not np.allclose(generate_day(0).mid, generate_day(1).mid)


def test_shapes(day):
    T = CFG.market.seconds_per_day + CFG.market.history_seconds
    assert day.mid.shape == (3, T)
    assert day.start == CFG.market.history_seconds


def test_book_is_well_formed(day):
    assert (day.half_spread > 0).all() and (day.step > 0).all()
    assert (day.top_bid > 0).all() and (day.top_ask > 0).all()
    assert np.isfinite(day.mid).all() and (day.mid > 0).all()


def test_venue_ordering_matches_table_iii(day):
    # A is the tightest and deepest venue, C the widest and thinnest
    hs = day.half_spread.mean(1)
    depth = (day.top_bid + day.top_ask).mean(1)
    assert hs[0] < hs[1] < hs[2]
    assert depth[0] > depth[1] > depth[2]


def test_latency_median_close_to_config(day):
    med = np.median(day.latency, axis=1)
    np.testing.assert_allclose(med, CFG.execution.median_latency_s, rtol=0.05)


def test_daily_volatility_order_of_magnitude(day):
    r = np.diff(np.log(day.mid[0, day.start:]))
    daily = r.std() * np.sqrt(len(r))
    assert 0.01 < daily < 0.1  # about 3.5% per day


def test_c_lags_a(day):
    """Venue C follows the efficient price with a two-second lag (cross-correlation peak)."""
    a = np.diff(np.log(day.mid[0]))[:20000]
    c = np.diff(np.log(day.mid[2]))[:20000]
    corr = [np.corrcoef(a[: len(a) - k], c[k:])[0, 1] for k in range(5)]
    assert int(np.argmax(corr)) == CFG.market.lag_s[2]
