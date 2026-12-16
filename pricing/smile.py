import numpy as np, pandas as pd
from pricing.implied_vol import implied_vol

def build_smile(calls, puts, S, r , q, T, min_oi=100, max_spread = 0.25):
    rows=[]
    for kind, df in [("call", calls), ("put", puts)]:
        df = df.copy()
        df["mid"] = (df["bid"] + df["ask"]) / 2
        df["spread"] = (df["ask"] - df["bid"]) / df["mid"]
        otm = df["strike"] > S if kind=="call" else df["strike"] < S
        ok = (df["bid"]>0) & (df["openInterest"]>= min_oi) & (df["spread"] <= max_spread) & otm
        for _, row in df[ok].iterrows():
            iv = implied_vol(row["mid"], S, row["strike"], r, T, kind=kind, q=q)
            if iv is not None:
                rows.append({"kind": kind, "strike": row["strike"], "mid": row["mid"], "iv": iv, "yahoo_iv": row.get("impliedVolatility", np.nan)})
    out = pd.DataFrame(rows).sort_values("strike")
    out["moneyness"] = out["strike"] / S
    return out