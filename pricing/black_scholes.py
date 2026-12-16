import math
import numpy as np
from scipy.stats import norm

def bs_greeks(S, K, r, sigma, T, option_type='call', q=0.0):
    """
    Calculate the Greeks for a European option using the Black-Scholes model.

    Returns:
        dict: A dictionary containing the calculated Greeks (Delta, Gamma, Vega, Theta, Rho).
    """
    # Placeholder for actual implementation
    d_1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d_2 = d_1 - sigma * np.sqrt(T)

    disc_q = np.exp(-q * T)      # dividend discount factor
    disc_r = np.exp(-r * T)      # interest discount factor
    phi_d1 = norm.pdf(d_1)
    is_call = option_type == 'call'

    greeks = {}
    greeks['Delta'] = disc_q * norm.cdf(d_1) if is_call else disc_q * (norm.cdf(d_1) - 1)
    greeks['Gamma'] = disc_q * phi_d1 / (S * sigma * np.sqrt(T))          # same for call and put
    greeks['Vega']  = S * disc_q * phi_d1 * np.sqrt(T) / 100              # per 1 vol point

    decay = -S * disc_q * phi_d1 * sigma / (2 * np.sqrt(T))               # time-value decay
    if is_call:
        theta = decay - r * K * disc_r * norm.cdf(d_2) + q * S * disc_q * norm.cdf(d_1)
    else:
        theta = decay + r * K * disc_r * norm.cdf(-d_2) - q * S * disc_q * norm.cdf(-d_1)
    greeks['Theta'] = theta / 365                                          # per calendar day

    greeks['Rho'] = (K * T * disc_r * norm.cdf(d_2) if is_call
                     else -K * T * disc_r * norm.cdf(-d_2)) / 100         # per 1% rate move
    return greeks

def bs_price(S, K, r, sigma, T, option_type='call', q=0.0):
    """
    Calculate the price of a European option using the Black-Scholes model.

    Returns:
        float: The calculated option price.
    """
    d_1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d_2 = d_1 - sigma * np.sqrt(T)
    if option_type == 'call':
        price = S * np.exp(-q * T) * norm.cdf(d_1) - K * np.exp(-r * T) * norm.cdf(d_2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d_2) - S * np.exp(-q * T) * norm.cdf(-d_1)
    return price



# test_greeks = bs_greeks(100, 100, 0.05, 0.2, 1, option_type='call')
# print(test_greeks)
# test_price_call = bs_price(100, 100, 0.05, 0.2, 1, option_type='call')
# print(test_price_call)
# test_price_put = bs_price(100, 100, 0.05, 0.2, 1, option_type='put')
# print(test_price_put)