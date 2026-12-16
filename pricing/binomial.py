import numpy as np

def _crr_params(r, sigma, T, N):
    """Shared CRR set-up: step length, up/down factors, risk-neutral probability, discount factor."""
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp(r * dt) - d) / (u - d)
    assert 0 < p < 1, "Risk-neutral probability p must be between 0 and 1."
    return dt, u, d, p, np.exp(-r * dt)


def _payoff(K, kind):
    return (lambda s: np.maximum(s - K, 0)) if kind == "call" else (lambda s: np.maximum(K - s, 0))


def crr_price(S, K, r, sigma, T, N, kind="call", style="european"):
    """Option price from an N-step CRR tree. Works for any N >= 1."""
    dt, u, d, p, disc = _crr_params(r, sigma, T, N)
    payoff = _payoff(K, kind)
    j = np.arange(N + 1)
    V = payoff(S * u**j * d**(N - j))                     # values at expiry, j = number of up-moves
    for i in range(N - 1, -1, -1):
        V = disc * (p * V[1:] + (1 - p) * V[:-1])         # roll back one step
        if style == "american":
            j = np.arange(i + 1)
            V = np.maximum(V, payoff(S * u**j * d**(i - j)))   # early-exercise check
    return V[0]


def crr_greeks(S, K, r, sigma, T, N, kind="call", style="european"):
    """Price, delta, gamma and theta (per year) read off the first two steps of the tree. Needs N >= 3."""
    if N < 3:
        raise ValueError("crr_greeks needs N >= 3 so that steps 0, 1 and 2 exist.")
    dt, u, d, p, disc = _crr_params(r, sigma, T, N)
    payoff = _payoff(K, kind)
    j = np.arange(N + 1)
    V = payoff(S * u**j * d**(N - j))
    saved = {}
    for i in range(N - 1, -1, -1):
        V = disc * (p * V[1:] + (1 - p) * V[:-1])
        if style == "american":
            j = np.arange(i + 1)
            V = np.maximum(V, payoff(S * u**j * d**(i - j)))
        if i <= 2:
            saved[i] = V.copy()                            # keep steps 0, 1, 2 (index 0 = lowest node)

    V0, V1, V2 = saved[0][0], saved[1], saved[2]
    S1 = np.array([S * d, S * u])
    S2 = np.array([S * d * d, S, S * u * u])

    delta = (V1[1] - V1[0]) / (S1[1] - S1[0])
    delta_up = (V2[2] - V2[1]) / (S2[2] - S2[1])
    delta_dn = (V2[1] - V2[0]) / (S2[1] - S2[0])
    gamma = (delta_up - delta_dn) / (0.5 * (S2[2] - S2[0]))
    theta = (V2[1] - V0) / (2 * dt)                        # per year; S2[1] == S because u*d == 1
    return {"Price": V0, "Delta": delta, "Gamma": gamma, "Theta": theta}


def crr_lattice(S, K, r, sigma, T, N, kind="call", style="european"):
    """Every node of an N-step CRR tree, for drawing.
    Returns lists per step i: stock prices, option values, early-exercise flags (index j = up-moves)."""
    dt, u, d, p, disc = _crr_params(r, sigma, T, N)
    payoff = _payoff(K, kind)
    prices = [S * u ** np.arange(i + 1) * d ** (i - np.arange(i + 1)) for i in range(N + 1)]
    values = [None] * (N + 1)
    exercise = [np.zeros(i + 1, dtype=bool) for i in range(N + 1)]
    values[N] = payoff(prices[N])
    holds = [None] * (N+1)
    holds[N] = values[N]
    for i in range(N - 1, -1, -1):
        hold = disc * (p * values[i + 1][1:] + (1 - p) * values[i + 1][:-1]) 
        holds[i] = hold 
        if style == "american":
            ex = payoff(prices[i])
            exercise[i] = (ex > hold) & (ex > 0)
            values[i] = np.maximum(hold, ex)
        else:
            values[i] = hold
    return prices, values, exercise, holds


#error zigzags due to even N < strike and odd N > strike. 
#use n+(n+1) to smooth out the zigzagging, or smoothing variants such as Leisen Reimer.
            
