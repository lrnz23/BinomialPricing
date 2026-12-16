import numpy as np
from scipy.stats import norm

def var_es(pnl, alpha=0.99):
    """VaR and ES as positive loss numbers from a P&L sample"""
    pnl = np.asarray(pnl)
    q = np.quantile(pnl, 1-alpha)
    return -q, -pnl[pnl <= q].mean()

def parametric_var(portfolio, daily_vol, alpha=0.99):
    """Delta-normal: P&L ~ Normal(0, (delta * S * daily_vol)^2)."""
    sd = abs(portfolio.greeks()["Delta"]) * portfolio.S * daily_vol
    z = norm.ppf(alpha)
    return z * sd, sd * norm.pdf(z) / (1-alpha)

def historical_var(portfolio, hist_returns, alpha=0.99):
    """Full reval under simulated normal daily returns."""
    base = portfolio.value()
    pnl = np.array([portfolio.value(spot_shock=x) - base for x in hist_returns])
    return var_es(pnl, alpha), pnl

def monte_carlo_var(portfolio, daily_vol, n=20_000, alpha=0.99, seed=0):
    """Full reval under simulated normal daily returns."""
    rets = np.random.default_rng(seed).standard_normal(n) * daily_vol
    return historical_var(portfolio, rets, alpha)

def backtest_var(pnl_series, var_series):
    """Count days where the loss > day's VaR."""
    breaches = np.asarray(pnl_series) < -np.asarray(var_series)
    return breaches.sum(), breaches

#As the book is short-gamma. delta-normal understates VaR
#Delta-hedging remains gamma risk
#monte-carlo is model-dependant and takes more compute, but captures gamma and dist.