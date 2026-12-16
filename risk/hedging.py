import numpy as np
from pricing.black_scholes import bs_price, bs_greeks

def simulate_gbm(S0, mu, sigma, T, n_steps, n_paths, seed=None):
    """Geometric Brownian Motion paths.

    Returns an array of shape (n_paths, n_steps + 1).
    Column 0, is S0, the final column is S_T.
    Each step's log return is (mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z, with Z ~ N(0, 1).
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    log_steps = (mu-0.5*sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.cumsum(log_steps, axis=1)
    return S0 * np.exp(np.hstack([np.zeros((n_paths, 1)), log_paths]))

def delta_hedge_pnl(paths, K, r, sigma_implied, T, option_type="call"):
    """P&L at expiry, per option, of selling one option at implied sigma
    and delta-hedging at every step of `paths` with Black_Scholes
    delta at implied sigma.
    """
    n_paths, n_cols = paths.shape
    n_steps = n_cols - 1
    dt = T / n_steps
    S0 = paths[:, 0]

    #Start: sell the option for premium, buy D shares to hedge
    premium = bs_price(S0, K, r, sigma_implied, T, option_type)
    delta = bs_greeks(S0, K, r, sigma_implied, T, option_type)["Delta"]
    cash = premium - delta * S0

    # Each step before expiry: earn interest, recompute delta, trade the difference.
    for i in range(1, n_steps):
        S = paths[:, i]
        tau = T - i * dt                                           # time left to expiry
        cash *= np.exp(r * dt)
        new_delta = bs_greeks(S, K, r, sigma_implied, tau, option_type)["Delta"]
        cash -= (new_delta - delta) * S                            # buy if delta rose, sell if it fell
        delta = new_delta

    # Expiry: one last period of interest, sell the shares, pay the option holder.
    S_T = paths[:, -1]
    cash *= np.exp(r * dt)
    payoff = np.maximum(S_T - K, 0) if option_type == "call" else np.maximum(K - S_T, 0)
    return cash + delta * S_T - payoff