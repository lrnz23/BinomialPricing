import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq #Newton's method can be used as well, but brentq is more robust.
from pricing.black_scholes import bs_price

def implied_vol(price, S, K, r, T, kind="call", q=0.0, lo=1e-4, hi=5.0):
    """
    Calculate the implied volatility using the Black-Scholes model.
    
    Parameters:
        price (float): The market price of the option.
        S (float): Current stock price.
        K (float): Strike price of the option.
        r (float): Risk-free interest rate.
        q (float): Dividend yield.
        T (float): Time to expiration in years.
        kind (str): Type of option ("call" or "put").
        
    Returns:
        float: The implied volatility.
    """
    # Define a function that calculates the difference between the market price and the BS price
    disc_S = S * np.exp(-q*T)
    disc_K = K * np.exp(-r*T)
    intrinsic = max(disc_S - disc_K, 0) if kind == "call" else max(disc_K - disc_S, 0)
    upper = disc_S if kind == "call" else disc_K
    if not (intrinsic < price < upper):
        return None
    f = lambda s: bs_price(disc_S, K, r, s, T, kind) - price
    try:
        return brentq(f, lo, hi, xtol=1e-8)
    except ValueError:  
        return None 