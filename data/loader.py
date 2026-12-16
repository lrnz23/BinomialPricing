import pandas as pd
import yfinance as yf

def get_spot(ticker):
    """
    Get the spot price of a given ticker using yfinance.

    Parameters:
    ticker (str): The ticker symbol for which to retrieve the spot price.

    Returns:
    float: The spot price of the ticker.
    """
    return yf.Ticker(ticker).history(period="5d")["Close"].iloc[-1]

def get_rate():
    return yf.Ticker("^IRX").history(period="5d")["Close"].iloc[-1] / 100

def get_option_chain(ticker, t_days = 30):
    """
    Get the option chain for a given ticker using yfinance.

    Parameters:
    ticker (str): The ticker symbol for which to retrieve the option chain.
    t_days (int): The number of days until expiration for the options.

    Returns:
    tuple: A tuple containing two DataFrames, one for calls and one for puts.
    """
    tk = yf.Ticker(ticker)
    td = pd.Timestamp.today().normalize()
    exp = min (tk.options, key=lambda d: abs((pd.Timestamp(d) - td).days - t_days))
    chain = tk.option_chain(exp)
    T = (pd.Timestamp(exp) - td).days / 365
    return chain.calls, chain.puts, exp, T