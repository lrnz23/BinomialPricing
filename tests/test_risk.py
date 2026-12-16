import pytest
from portfolio import Portfolio, Position
from risk.hedging import simulate_gbm, delta_hedge_pnl


@pytest.fixture
def book():
    """The five-option sample book used in the notebooks and dashboard."""
    b = Portfolio(S=100, r=0.05)
    for p in [Position("call", 100, 0.25, 0.20, -10), Position("put", 100, 0.25, 0.20, -10),
              Position("call", 110, 0.25, 0.18, 10), Position("put", 90, 0.25, 0.24, 10),
              Position("call", 100, 1.00, 0.20, 5)]:
        b.add(p)
    return b


def test_greeks_add_up(book):
    net = book.greeks()
    for greek in ("Delta", "Gamma", "Vega", "Theta", "Rho"):
        total = sum(p.greeks(book.S, book.r)[greek] for p in book.positions)
        assert net[greek] == pytest.approx(total)


def test_zero_shock_gives_zero_pnl(book):
    assert book.value(spot_shock=0, vol_shock=0) - book.value() == pytest.approx(0)


def test_shocks_go_to_the_right_place(book):
    assert book.value(spot_shock=0.10) - book.value() == pytest.approx(1802, abs=1)
    assert book.value(vol_shock=0.05) - book.value() == pytest.approx(352, abs=1)


def test_hedged_pnl_fair_when_realised_equals_implied():
    paths = simulate_gbm(100, 0.05, 0.20, 1.0, 252, 2000, seed=1)
    pnl = delta_hedge_pnl(paths, 100, 0.05, 0.20, 1.0, "call")
    assert abs(pnl.mean()) < 3 * pnl.std() / len(pnl) ** 0.5    # within 3 standard errors of zero


def test_realised_above_implied_loses_money():
    paths = simulate_gbm(100, 0.05, 0.25, 1.0, 252, 1000, seed=1)
    assert delta_hedge_pnl(paths, 100, 0.05, 0.20, 1.0, "call").mean() < 0
