from dataclasses import dataclass, field
from pricing.black_scholes import bs_price, bs_greeks

GREEKS = ('Delta', 'Gamma', 'Vega', 'Theta', 'Rho')

@dataclass
class Position:
    option_type: str  # 'call' or 'put'
    K: float  # Strike price
    T: float  # Time to expiration in years
    sigma: float  # Volatility for this strike
    qty: int  # Quantity of options held. + long, - short in # of contracts
    mult: int = 100  # Multiplier for the option (e.g., 100 for standard options)

    def value(self, S, r, spot_shock=0.0, vol_shock=0.0):
        """
        Calculate the value of the position given the current stock price S and risk-free rate r.
        Optionally, apply a shock to the spot price and volatility.
        """
        S_new = S * (1 + spot_shock)
        sig_new = max(self.sigma + vol_shock, 1e-4)
        return self.qty * self.mult * bs_price(S_new, self.K, r, sig_new, self.T, self.option_type)
    
    def greeks(self, S, r, spot_shock=0.0, vol_shock=0.0):
        """
        Calculate the Greeks for the position given the current stock price S and risk-free rate r.
        Returns a dictionary with the Greeks scaled by quantity and multiplier.
        """
        S_new = S * (1 + spot_shock)
        sig_new = max(self.sigma + vol_shock, 1e-4)
        greeks = bs_greeks(S_new, self.K, r, sig_new, self.T, self.option_type)
        return {g: greeks[g] * self.qty * self.mult for g in GREEKS}
    
@dataclass
class Portfolio:
    S: float
    r: float
    positions: list[Position] = field(default_factory=list)

    def add(self,pos):
        self.positions.append(pos)
        return self #chaining
    
    def value(self, spot_shock=0.0, vol_shock=0.0):
        """
        Calculate the total value of the portfolio given the current stock price S and risk-free rate r.
        Optionally, apply a shock to the spot price and volatility.
        """
        return sum(pos.value(self.S, self.r, spot_shock, vol_shock) for pos in self.positions)
    
    def greeks(self, spot_shock=0.0, vol_shock=0.0):
        """
        Calculate the total Greeks for the portfolio given the current stock price S and risk-free rate r.
        Returns a dictionary with the total Greeks.
        """
        total_greeks = {g: 0.0 for g in GREEKS}
        for pos in self.positions:
            for k, v in pos.greeks(self.S, self.r, spot_shock, vol_shock).items():
                total_greeks[k] += v
        return total_greeks