import pytest
from pricing.black_scholes import bs_price, bs_greeks
from pricing.binomial import crr_price, crr_greeks, crr_lattice

# Base case used throughout: S = K = 100, r = 5%, sigma = 20%, T = 1 year
BASE = dict(S=100, K=100, r=0.05, sigma=0.20, T=1.0)


def test_black_scholes_known_values():
    assert bs_price(**BASE, option_type="call") == pytest.approx(10.4506, abs=1e-4)
    assert bs_price(**BASE, option_type="put") == pytest.approx(5.5735, abs=1e-4)


def test_put_call_parity():
    call = bs_price(**BASE, option_type="call")
    put = bs_price(**BASE, option_type="put")
    assert call - put == pytest.approx(100 - 100 * 2.718281828 ** (-0.05), abs=1e-6)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    g = bs_greeks(**BASE, option_type=kind)
    price = lambda **bump: bs_price(**{**BASE, **bump}, option_type=kind)
    h = 1e-4
    assert g["Delta"] == pytest.approx((price(S=100 + h) - price(S=100 - h)) / (2 * h), abs=1e-6)
    assert g["Gamma"] == pytest.approx((price(S=100.01) - 2 * price() + price(S=99.99)) / 1e-4, abs=1e-5)
    assert g["Vega"] == pytest.approx((price(sigma=0.2 + h) - price(sigma=0.2 - h)) / (2 * h) / 100, abs=1e-6)


def test_gamma_same_for_call_and_put():
    assert bs_greeks(**BASE, option_type="call")["Gamma"] == pytest.approx(bs_greeks(**BASE, option_type="put")["Gamma"])


def test_binomial_converges_to_black_scholes():
    assert crr_price(**BASE, N=1000, kind="call") == pytest.approx(bs_price(**BASE, option_type="call"), abs=0.005)


def test_american_call_equals_european_call():
    assert crr_price(**BASE, N=500, kind="call", style="american") == pytest.approx(
        crr_price(**BASE, N=500, kind="call", style="european"), abs=1e-9)


def test_american_put_worth_more_than_european():
    assert crr_price(**BASE, N=500, kind="put", style="american") > crr_price(**BASE, N=500, kind="put", style="european")


def test_two_step_american_put_worked_example():
    assert crr_price(**BASE, N=2, kind="put", style="american") == pytest.approx(5.7377, abs=1e-3)


def test_tree_greeks_match_black_scholes():
    tree = crr_greeks(**BASE, N=1000, kind="call")
    bs = bs_greeks(**BASE, option_type="call")
    assert tree["Delta"] == pytest.approx(bs["Delta"], abs=2e-3)
    assert tree["Gamma"] == pytest.approx(bs["Gamma"], abs=2e-4)


def test_lattice_root_equals_price():
    prices, values, exercise, *_ = crr_lattice(**BASE, N=50, kind="put", style="american")
    assert values[0][0] == pytest.approx(crr_price(**BASE, N=50, kind="put", style="american"))
