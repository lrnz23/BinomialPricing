import streamlit as st, numpy as np, pandas as pd
import plotly.graph_objects as go

from pricing.black_scholes import bs_price, bs_greeks
from pricing.binomial import crr_price, crr_lattice, crr_greeks
from risk.hedging import simulate_gbm, delta_hedge_pnl
from portfolio import Portfolio, Position
from risk.scenarios import scenario_grid
from risk.var import parametric_var, monte_carlo_var

st.set_page_config(page_title="Options pricing + Risk engine", layout="wide")

#Chart styles
FONT = "Georgia, 'Times New Roman', serif"
INK, ACCENT, LOSS, GAIN, GREY = "#1a1a1a", "#1f3a5f", "#b23b3b", "#2e7d4f", "#8a8a8a"

def style(fig, height=420):
    fig.update_layout(template="simple_white", font=dict(family=FONT, size=13, color=INK),
                      height=height, margin=dict(l=10, r=10, t=40, b=10))
    return fig

# 1. Sidebar
with st.sidebar:
    st.header("Inputs")
    S = st.number_input("Spot S", value=100.0, min_value=0.01)
    K = st.number_input("Strike K", value=100.0, min_value=0.01)
    r = st.number_input("Risk-free rate r", value=0.05, step=0.005, format="%.4f")
    sigma = st.number_input("Volatility σ", value=0.20, min_value=0.01, step=0.01, format="%.4f")
    T = st.number_input("Maturity T (yrs)", value=1.0, min_value=0.01, step=0.25)
    N = int(st.number_input("Lattice steps N", value=200, min_value=2, max_value=2000, step=50))
    n_draw = int(st.slider("Steps to draw", 2, 60, 8, help="The drawn tree is capped for legibility; pricing uses N."))
    n_conv = int(st.number_input("Convergence up to N", value=200, min_value=10, max_value=1000, step=50))
    kind = st.radio("Option type", ["call", "put"], horizontal=True)
    style_ = st.radio("Exercise", ["european", "american"], horizontal=True)
st.title("Options Pricing and Risk Engine")
st.caption("Binomial (CRR) and Black-Scholes pricing, portfolio stress tests, Greeks and Value at Risk.")

# 2. Single-option price and Greeks
tree = crr_price(S, K, r, sigma, T, N, kind, style_)
bs = bs_price(S, K, r, sigma, T, kind)

if style_ == "european":
    g = bs_greeks(S, K, r, sigma, T, kind) # exact: vega /pt, theta /day, rho /1%
else: # American: read off the tree, bump for vega and rho
    tg = crr_greeks(S, K, r, sigma, T, N, kind, style_)
    h = 0.01
    g = {"Delta": tg["Delta"], "Gamma": tg["Gamma"], "Theta": tg["Theta"] / 365,
         "Vega": (crr_price(S, K, r, sigma+h, T, N, kind, style_) 
                  - crr_price(S, K, r, sigma - h, T, N, kind, style_)) / (2*h) / 100,
                  "Rho": (crr_price(S,K,r+h,sigma,T,N,kind,style_)-crr_price(S,K,r-h,sigma,T,N,kind,style_)) 
                  / (2*h)/100 
        }
c1, c2, c3 = st.columns(3)
c1.metric(f"Binomial price (N = {N}, {style_})", f"{tree:.4f}")
c2.metric("Black-Scholes (European)", f"{bs:.4f}")
c3.metric("Binomial - BS" if style_ == "european" else "Early-exercise premium", f"{tree-bs:+.4f}")

cols = st.columns(5)
for col, (name,val,unit) in zip(cols,
                                [("Δ Delta", g["Delta"], ""), 
                                 ("Γ Gamma", g["Gamma"], ""), 
                                 ("ν Vega", g["Vega"], " / vol pt"), 
                                 ("Θ Theta", g["Theta"], " / day"), 
                                 ("ρ Rho", g["Rho"], " / 1%")]):
    col.metric(name+unit, f"{val:.4f}")

pricer,scen, greeks_tab, var_tab, hedge_tab, maths = st.tabs(["Pricer", "Scenarios", "Greeks", "Value at Risk", "Hedging", "Maths"])

@st.cache_data
def convergence(S, K, r, sigma, T, kind, style_, n_max):
    ns = np.arange(3, n_max + 1)
    return ns, np.array([crr_price(S, K, r, sigma, T, int(n), kind, style_) for n in ns])

# 3. Pricer: lattice & convergence
with pricer:
    prices, values, exercise, holds = crr_lattice(S, K, r, sigma, T, n_draw, kind, style_)
    xs, ys, vs, ss, ex, hs, es = [], [], [], [], [], [], []
    edge_x, edge_y = [], []
    for i in range(n_draw + 1):
        for j in range(i + 1):
            s_node = prices[i][j]
            xs.append(i)
            ys.append(2 * j - i)
            vs.append(values[i][j])
            ss.append(s_node)
            ex.append(exercise[i][j])
            hs.append(holds[i][j])
            es.append(max(s_node - K, 0) if kind == "call" else max(K - s_node, 0))
            if i < n_draw:
                for jj in (j, j+1):
                    edge_x += [i, i+1, None]
                    edge_y += [2 *j-i, 2*jj - (i + 1), None]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y,mode="lines", 
                            line=dict(color='#d0d0d0',width=1), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers",
                            marker=dict(size=max(6, 22 - n_draw // 3), color=vs, colorscale="Blues",
                                        colorbar=dict(title="Option value"), line=dict(color=INK, width=0.5)),
                            customdata=np.c_[ss, vs, hs, es],
                            hovertemplate="Step %{x}<br>S = %{customdata[0]:.2f}<br>Value = %{customdata[1]:.4f}"
                            "<br>Hold = %{customdata[2]:.4f}<br>Exercise now = %{customdata[3]:.4f}<extra></extra>"))
    if any(ex):
        fig.add_trace(go.Scatter(x=np.array(xs)[ex], y=np.array(ys)[ex], mode="markers", name="Exercise early",
                                marker=dict(size=max(10, 28 - n_draw // 3), color="rgba(0,0,0,0)", line=dict(color=LOSS, width=2)),
                                hoverinfo="skip"))
    fig.update_layout(title=f"CRR lattice ({kind}, {n_draw} steps drawn)", showlegend=False,
                            xaxis_title="Step i", yaxis_title="Net up-moves (2j − i)")
    st.plotly_chart(style(fig), width="stretch")
    if style_ == "american":
        st.caption("Red Rings -> Exercise now > hold price")
    ns, cps = convergence(S, K, r, sigma, T, kind, style_, n_conv)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ns, y=cps, mode="lines", line=dict(color=ACCENT, width=1.2), name="Binomial"))
    fig.add_hline(y=bs, line=dict(color=LOSS, dash="dash", width=1), annotation_text=f"Black-Scholes {bs:.4f}")
    fig.update_layout(title="Binomial price vs number of steps", xaxis_title="N", yaxis_title="Price", showlegend=False)
    st.plotly_chart(style(fig, 360), width="stretch")

# 4. Scenarios
DEFAULT_BOOK = pd.DataFrame({
    "type": ["call", "put", "call", "put", "call"],
    "strike": [100.0, 100.0, 110.0, 90.0, 100.0],
    "years": [0.25, 0.25, 0.25, 0.25, 1.0],
    "vol": [0.20, 0.20, 0.18, 0.24, 0.20],
    "qty": [-10, -10, 10, 10, 5],
})

with scen:
    st.subheader("Book")
    st.caption("Edit, add or delete rows. Qty is in contracts of 100s shares; "
    "<0 is short. Takes S and r.")
    book_df = st.data_editor(DEFAULT_BOOK, num_rows="dynamic", width="stretch",
            column_config={"type": st.column_config.SelectboxColumn(options=["call", "put"])})
    book = Portfolio(S=S, r=r)
    for row in book_df.dropna().itertuples():
        book.add(Position(row.type, row.strike, row.years, row.vol, int(row.qty)))
    
    a, b = st.columns(2)
    spot_max = a.slider("Spot shock range (±%)", 2, 30, 10, step=2)
    vol_max = b.slider("Vol shock range (± points)", 1, 15, 5)
    spot_shocks = np.linspace(-spot_max, spot_max, 11) / 100
    vol_shocks = np.linspace(-vol_max, vol_max, 11) / 100
    grid = scenario_grid(book, spot_shocks, vol_shocks)

    z = grid.values
    lim = max(abs(z).max(), 1e-9)
    worst = np.unravel_index(z.argmin(), z.shape)
    fig = go.Figure(go.Heatmap(z=z, x=list(grid.columns), y=[f"{v:+.0f}" for v in vol_shocks * 100],
        colorscale=[[0, LOSS], [0.5, "#ffffff"], [1, GAIN]], zmin=-lim, zmax=lim,
        text=np.vectorize(lambda v: f"{v:,.0f}")(z), texttemplate="%{text}",
        colorbar=dict(title="P&L ($)"),
        hovertemplate="Spot %{x}, vol %{y} pts<br>P&L %{z:,.0f}<extra></extra>"))
    fig.add_shape(type="rect", x0=worst[1] - 0.5, x1=worst[1] + 0.5, y0=worst[0] - 0.5, y1=worst[0] + 0.5,
        line=dict(color=INK, width=2))
    fig.update_layout(title="Book P&L under spot and volatility shocks (full revaluation)",
        xaxis_title="Spot shock", yaxis_title="Vol shock (points)")
    st.plotly_chart(style(fig, 520), width="stretch")
    st.write(f"Worst cell: **{z.min():,.0f}** at spot {grid.columns[worst[1]]}, vol {vol_shocks[worst[0]] * 100:+.0f} points. "
        f"Book value now: {book.value():,.0f}.")
    
# 5. Greeks
with greeks_tab:
    net = book.greeks()
    units = {"Delta": "shares", "Gamma": "shares per $1", 
            "Vega": "$ per vol point", "Theta": "$ per day", "Rho": "$ per 1%"}
    st.dataframe(pd.DataFrame({"Net": net, "Unit": units}).style.format({"Net": "{:,.2f}"}), width="stretch")
    left, right = st.columns(2)
    per = [p.greeks(book.S, book.r)["Delta"] for p in book.positions]
    labels = [f"{p.qty:+d} {p.option_type} K{p.K:g} {p.T:g}y" for p in book.positions]
    fig = go.Figure(go.Waterfall(x=labels + ["Net"], y=per + [net["Delta"]], measure=["relative"] * len(per) + ["total"],
        increasing=dict(marker_color=GAIN), decreasing=dict(marker_color=LOSS),
        totals=dict(marker_color=ACCENT), connector=dict(line=dict(color=GREY, width=0.5)),
        text=[f"{v:+.0f}" for v in per + [net["Delta"]]], textposition="outside"))
    fig.update_layout(title="Position deltas add up to net delta", yaxis_title="Delta (shares)")
    left.plotly_chart(style(fig, 400), width="stretch")

    shocks = np.linspace(-spot_max, spot_max, 61) / 100
    deltas = [book.greeks(spot_shock=s)["Delta"] for s in shocks]
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=S * (1 + shocks), y=deltas, line=dict(color=ACCENT, width=2), name="Net delta"))
    fig.add_trace(go.Scatter(x=S * (1 + shocks), y=net["Delta"] + net["Gamma"] * S * shocks,
        line=dict(color=GREY, dash="dash", width=1), name="Δ + Γ·ΔS"))
    fig.add_vline(x=S, line=dict(color=GREY, dash="dot", width=1))
    fig.update_layout(title="Net delta vs stock price (slope = gamma)", xaxis_title="Stock price", yaxis_title="Delta (shares)")
    right.plotly_chart(style(fig, 400), width="stretch")

    s_pick = st.select_slider("Greeks post spot shock", 
        options=[f"{x:+.0%}" for x in spot_shocks], value="+0%")
    v_pick = st.select_slider(" and post vol shock (points)",
        options=[f"{x:+.0f}" for x in vol_shocks * 100], value="+0")
    after = book.greeks(spot_shock=float(s_pick.strip("%")) / 100, vol_shock=float(v_pick) / 100)
    st.dataframe(pd.DataFrame({"Before":net, "After": after, 
        "Change": pd.Series(after)-pd.Series(net)}).style.format("{:,.2f}"), width="stretch")
    
@st.cache_data
def mc_var(positions, S, r, daily_vol, alpha, n):
    pf = Portfolio(S=S, r=r)
    for p in positions:
        pf.add(Position(*p))
    (var, es), pnl = monte_carlo_var(pf, daily_vol, n=n, alpha=alpha)
    return var, es, pnl

# 6. VaR tab
with var_tab:
    a, b, c = st.columns(3)
    alpha = a.selectbox("Confidence", [0.95, 0.99], index = 1, format_func=lambda x: f"{x:.0%}")
    stock_vol = b.number_input("Stock vol (annual)", value=float(sigma), min_value=0.01,
        step=0.01, format="%.2f")
    n_sims = c.selectbox("Monte Carlo draws", [5_000, 20_000, 50_000], index=1)
    daily_vol = stock_vol / np.sqrt(252)

    p_var, p_es = parametric_var(book, daily_vol, alpha)
    key = tuple((p.option_type, p.K, p.T, p.sigma, p.qty) for p in book.positions)
    m_var, m_es, pnl = mc_var(key, S, r, daily_vol, alpha, n_sims)
    
    st.dataframe(pd.DataFrame({"VaR ($)": [p_var, m_var], "Expected shortfall ($)": [p_es, m_es]},
                              index=["Delta-normal", "Monte Carlo, full revaluation"]).style.format("{:,.0f}"),
                 width="stretch")
    fig = go.Figure(go.Histogram(x=pnl, nbinsx=80, marker_color=ACCENT, opacity=0.75))
    fig.add_vline(x=-m_var, line=dict(color=LOSS, width=2), annotation_text=f"VaR {m_var:,.0f}")
    fig.add_vline(x=-m_es, line=dict(color=LOSS, dash="dash", width=1), annotation_text=f"ES {m_es:,.0f}",
                  annotation_position="bottom left")
    fig.update_layout(title=f"One-day P&L distribution ({n_sims:,} simulated days)", xaxis_title="P&L ($)",
                      yaxis_title="Days", showlegend=False)
    st.plotly_chart(style(fig, 400), width="stretch")
    st.caption("Spot is the only risk factor here; volatility is held fixed. The book is held unchanged over the day.")

@st.cache_data
def hedge_sim(S, K, r, sigma_imp, sigma_real, T, steps, n_paths, kind, seed):
    """P&L per option of selling at sigma_imp and delta-hedging `steps` times, when the stock moves at sigma_real."""
    paths = simulate_gbm(S, r, sigma_real, T, steps, n_paths, seed=seed)
    pnl = delta_hedge_pnl(paths, K, r, sigma_imp, T, kind)
    rv = np.log(paths[:, 1:] / paths[:, :-1]).std(axis=1, ddof=1) * np.sqrt(steps / T)   # each path's realised vol
    return pnl, rv


def summarise(pnl):
    return {"Mean": pnl.mean(), "Std dev": pnl.std(), "5th pct": np.percentile(pnl, 5),
            "% profitable": (pnl > 0).mean() * 100}

# 7. Hedge
with hedge_tab:
    st.write(f"Sell one {kind} (K = {K:g}, T = {T:g}y) at the sidebar's volatility **{sigma:.0%}** as implied, "
             "delta-hedge it with Black-Scholes delta, and measure P&L at expiry across simulated price paths. "
             "Realised volatility below implied makes money; above it loses.")
    a, b, c, d = st.columns(4)
    lo = a.number_input("Realised vol: low", value=max(sigma - 0.05, 0.01), min_value=0.01, step=0.01, format="%.2f")
    hi = b.number_input("Realised vol: high", value=sigma + 0.05, min_value=0.01, step=0.01, format="%.2f")
    freq = c.selectbox("Rebalance", ["daily", "weekly"], index=0)
    n_paths = d.selectbox("Paths", [500, 1000, 5000], index=1)
    steps = max(int(round(T * (252 if freq == "daily" else 52))), 2)

    runs = {f"Realised {v:.0%}": hedge_sim(S, K, r, sigma, v, T, steps, n_paths, kind, 1)[0] for v in (lo, sigma, hi)}
    weekly_steps = max(int(round(T * 52)), 2)
    daily_steps = max(int(round(T * 252)), 2)
    runs_freq = {"Weekly": hedge_sim(S, K, r, sigma, sigma, T, weekly_steps, n_paths, kind, 1)[0],
                 "Daily": hedge_sim(S, K, r, sigma, sigma, T, daily_steps, n_paths, kind, 1)[0]}
    premium = bs_price(S, K, r, sigma, T, kind)
    vega_pt = bs_greeks(S, K, r, sigma, T, kind)["Vega"]

    st.dataframe(pd.DataFrame({k: summarise(v) for k, v in runs.items()}).T.style.format(
        {"Mean": "{:+.3f}", "Std dev": "{:.3f}", "5th pct": "{:+.3f}", "% profitable": "{:.0f}%"}), width="stretch")
    st.caption(f"Premium received {premium:.2f}; vega {vega_pt:.3f} per vol point, so each point of realised vs implied "
               f"is worth about {vega_pt:.2f} per option on average. {steps} rebalances per path.")

    left, right = st.columns(2)
    fig = go.Figure()
    for (name, pnl), col in zip(runs.items(), [GAIN, GREY, LOSS]):
        fig.add_trace(go.Histogram(x=pnl, name=name, opacity=0.55, marker_color=col, nbinsx=60))
    fig.update_layout(barmode="overlay", title=f"Realised vs implied ({freq} hedge)",
                      xaxis_title="P&L per option at expiry", yaxis_title="Paths", legend=dict(orientation="h", y=-0.2))
    fig.add_vline(x=0, line=dict(color=INK, width=1))
    left.plotly_chart(style(fig, 400), width="stretch")

    fig = go.Figure()
    for (name, pnl), col in zip(runs_freq.items(), ["#c98a2b", ACCENT]):
        fig.add_trace(go.Histogram(x=pnl, name=f"{name}: std {pnl.std():.2f}", opacity=0.55, marker_color=col, nbinsx=60))
    fig.update_layout(barmode="overlay", title="Realised = implied: hedge frequency changes the spread",
                      xaxis_title="P&L per option at expiry", yaxis_title="Paths", legend=dict(orientation="h", y=-0.2))
    fig.add_vline(x=0, line=dict(color=INK, width=1))
    right.plotly_chart(style(fig, 400), width="stretch")

    pnl_s, rv_s = hedge_sim(S, K, r, sigma, sigma, T, daily_steps, n_paths, kind, 3)
    fig = go.Figure(go.Scatter(x=rv_s * 100, y=pnl_s, mode="markers", marker=dict(size=4, color=ACCENT, opacity=0.5)))
    fig.add_vline(x=sigma * 100, line=dict(color=GREY, dash="dash", width=1), annotation_text=f"implied {sigma:.0%}")
    fig.add_hline(y=0, line=dict(color=INK, width=1))
    fig.update_layout(title=f"Each path: P&L falls as realised vol rises (correlation {np.corrcoef(rv_s, pnl_s)[0, 1]:.2f})",
                      xaxis_title="Realised volatility of the path (%)", yaxis_title="P&L per option")
    st.plotly_chart(style(fig, 380), width="stretch")
    st.caption("Assumes European exercise, constant volatility within each path, no transaction costs and no jumps.")

# 8. Maths
with maths:
    st.latex(r"C = S N(d_1) - K e^{-rT} N(d_2), \quad d_{1,2} = \frac{\ln(S/K) + (r \pm \tfrac12\sigma^2)T}{\sigma\sqrt{T}}")
    st.latex(r"u = e^{\sigma\sqrt{\Delta t}}, \quad d = 1/u, \quad p = \frac{e^{r\Delta t} - d}{u - d}")
    st.latex(r"V_i^j = \max\Big(\text{payoff}(S_i^j),\; e^{-r\Delta t}\big[p V_{i+1}^{j+1} + (1-p) V_{i+1}^j\big]\Big)")
    st.markdown("The binomial price converges to Black-Scholes as N grows; the zig-zag comes from terminal nodes "
                "jumping across the strike. American puts can be worth exercising early; calls on non-dividend stocks never are.")
