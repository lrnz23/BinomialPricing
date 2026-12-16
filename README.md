# Options Pricing and Risk Engine
[![tests](https://github.com/lrnz23/binomialpricing/actions/workflows/tests.yml/badge.svg)](https://github.com/lrnz23/binomialpricing/actions/workflows/tests.yml)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://lrnz23-options.streamlit.app)

A Python engine that prices European and American options with Black-Scholes and a binomial (CRR) tree, backs out
implied volatility from market data, and measures the risk of an options book: Greeks, spot and volatility stress
tests, delta-hedging P&L and Value at Risk. Every number in the dashboard comes from tested modules.

![Dashboard: pricer tab](docs/images/pricer.png)

## Highlights

| Result | Value |
| --- | --- |
| Binomial vs Black-Scholes, at-the-money call, N = 1,000 | 10.4486 vs 10.4506 (error 0.002) |
| Early-exercise premium, American at-the-money put | 0.52 (6.09 vs 5.57) |
| Worst stress-test loss, sample 5-option book | −$4,075 (spot −10%, vol −5 points) |
| 99% one-day VaR, sample book | $649 delta-normal vs $750 full revaluation |
| Delta-hedged short call, realised vol 15% / 20% / 25% vs 20% implied | +1.96 / +0.01 / −1.96 mean P&L per option |

## Features

- **Pricing:** Black-Scholes with dividend yield; CRR binomial tree for European and American exercise
- **Greeks:** closed-form for European options; read off the tree (plus bump-and-reprice for vega and rho) for American
- **Implied volatility:** Brent's-method solver; SPY volatility skew from live option chains (yfinance)
- **Portfolio risk:** net Greeks, full-revaluation scenario grid, Greeks before and after a shock
- **Hedging:** Monte Carlo delta-hedging showing the gamma-versus-theta trade-off
- **Value at Risk:** delta-normal and Monte Carlo VaR and expected shortfall
- **Dashboard:** interactive Streamlit app with lattice, convergence, heatmap, Greeks, VaR and hedging tabs

## Screenshots

| Scenario grid | Greeks |
| --- | --- |
| ![Scenario heatmap](docs/images/scenarios.png) | ![Greeks panels](docs/images/greeks.png) |

| Value at Risk | Delta hedging |
| --- | --- |
| ![VaR histogram](docs/images/var.png) | ![Hedging distributions](docs/images/hedging.png) |

## Project structure

```
app.py                  Streamlit dashboard
portfolio.py            Position and Portfolio: value and Greeks under shocks
pricing/
  black_scholes.py      prices and Greeks
  binomial.py           CRR price, Greeks and full lattice
  implied_vol.py        implied-volatility solver
risk/
  scenarios.py          spot x volatility stress grid
  hedging.py            GBM simulation and delta-hedging P&L
  var.py                VaR, expected shortfall, backtesting
data/loader.py          yfinance downloads
notebooks/              write-ups: convergence, smile, scenarios, hedging, VaR
tests/                  pytest suite
```

## Run it locally

```bash
git clone https://github.com/lrnz23/binomialpricing.git
cd binomialpricing
pip install -r requirements.txt
pytest                     # run the tests
streamlit run app.py       # open the dashboard at localhost:8501
```

## How it is tested

- Black-Scholes against known values (call 10.4506, put 5.5735) and put-call parity
- Every Greek against finite differences, for calls and puts, with and without dividends
- Binomial tree converging to Black-Scholes; American call equal to European call; American put above European put
- Implied-volatility round trip (price at 20%, solve back to 20%)
- Portfolio Greeks adding up across positions; zero shock giving zero P&L
- Hedged P&L centred on zero when realised volatility equals implied

## Method notes

- **Binomial tree:** u = e^(σ√Δt), d = 1/u, p = (e^(rΔt) − d)/(u − d); American options take the larger of exercise and hold at every node.
- **Convergence:** error shrinks like 1/N but zig-zags between odd and even N as terminal nodes cross the strike.
- **Scenario grid:** instantaneous shocks, parallel volatility moves, full revaluation of every position.
- **Hedging:** sell at implied volatility, rebalance with Black-Scholes delta, earn interest on cash.

## Limitations and next steps

- Constant volatility within each model; no stochastic or local volatility
- Continuous dividend yield only; no discrete dividends
- No transaction costs or price jumps in the hedging simulation
- VaR uses spot as the only risk factor
- Next: discrete dividends in the tree, Leisen-Reimer smoothing, historical-data VaR backtest, volatility-surface shocks

## Author

Andre Garcia · ICT undergraduate, Singapore University of Social Sciences ·
[LinkedIn](https://linkedin.com/in/andre-garcia23) · [Portfolio](https://lrnz23.github.io)
