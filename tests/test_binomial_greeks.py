import pytest
from pricing.binomial import crr_greeks
from pricing.black_scholes import bs_greeks

BASE = dict(S=100, K=100, r=0.05, sigma=0.20, T=1.0)
N = 1000

@pytest.mark.parametrize("kind", ["call", "put"])
def test_european_tree_greeks_match_black_scholes(kind):
    tree = crr_greeks(**BASE, N=N, kind=kind, style="european")
    bs = bs_greeks(**BASE, option_type=kind)
    assert tree["Delta"] == pytest.approx(bs["Delta"], abs=2e-3)
    assert tree["Gamma"] == pytest.approx(bs["Gamma"], abs=2e-4)
    assert tree["Theta"]/365 == pytest.approx(bs["Theta"], abs=2e-2)   # both per year

def test_gamma_is_positive_and_same_for_call_and_put():
    call = crr_greeks(**BASE, N=N, kind="call")
    put = crr_greeks(**BASE, N=N, kind="put")
    assert call["Gamma"] > 0
    assert call["Gamma"] == pytest.approx(put["Gamma"], abs=1e-6)

def test_call_and_put_delta_differ_by_one():
    call = crr_greeks(**BASE, N=N, kind="call")
    put = crr_greeks(**BASE, N=N, kind="put")
    assert call["Delta"] - put["Delta"] == pytest.approx(1.0, abs=1e-6)

def test_american_call_greeks_equal_european_without_dividends():
    eu = crr_greeks(**BASE, N=N, kind="call", style="european")
    am = crr_greeks(**BASE, N=N, kind="call", style="american")
    for g in ("Price", "Delta", "Gamma", "Theta"):
        assert am[g] == pytest.approx(eu[g], abs=1e-9)

def test_american_put_is_more_negative_delta_than_european():
    eu = crr_greeks(**{**BASE, "S": 85}, N=N, kind="put", style="european")
    am = crr_greeks(**{**BASE, "S": 85}, N=N, kind="put", style="american")
    assert am["Delta"] < eu["Delta"]          # about -0.85 vs -0.68
    assert am["Price"] > eu["Price"]
