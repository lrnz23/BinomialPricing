import numpy as np, pandas as pd

def scenario_grid(portfolio, spot_shocks, vol_shocks):
    """
    Calculate the portfolio value for a grid of spot and volatility shocks.

    Parameters:
        portfolio (Portfolio): The portfolio object.
        spot_shocks (list or np.array): List of spot price shocks (as percentages).
        vol_shocks (list or np.array): List of volatility shocks (as percentages).

    Returns:
        pd.DataFrame: A DataFrame containing the portfolio values for each combination of spot and volatility shocks.
    """
    base_val = portfolio.value()
    grid = np.array([[portfolio.value(s,v) - base_val for s in spot_shocks] for v in vol_shocks])
    return pd.DataFrame(grid, index=pd.Index([round(v*100) for v in vol_shocks], name="Vol shock (pts)"), 
                        columns=pd.Index([f"{s:+.0%}" for s in spot_shocks], name="Spot shock (%)"))

def taylor_pnl(greeks, S, spot_shock, vol_shock):
    """
    Calculate the PnL using a Taylor expansion based on the Greeks.

    Parameters:
        greeks (dict): A dictionary containing the Greeks (Delta, Gamma, Vega).
        S (float): Current stock price.
        spot_shock (float): Shock to the spot price (as a percentage).
        vol_shock (float): Shock to the volatility (as a percentage).

    Returns:
        float: The estimated PnL based on the Taylor expansion.
    """
    dS = S * spot_shock
    return greeks['Delta'] * dS + 0.5*greeks['Gamma'] * dS**2 + greeks['Vega'] * vol_shock*100