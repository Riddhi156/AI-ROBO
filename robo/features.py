"""Technical and fundamental features, cross-sectionally ranked on each date."""
import numpy as np
import pandas as pd

HORIZON = 21  # trading days predicted ahead
TECHNICAL = ["mom_5", "mom_21", "mom_63", "mom_126", "mom_252", "vol_21", "vol_63",
             "rsi_14", "px_sma_50", "sma_50_200", "macd", "volume_z", "range_21"]
FUNDAMENTAL = ["roe", "net_margin", "equity_ratio", "revenue_growth", "earnings_growth"]
FEATURES = TECHNICAL + FUNDAMENTAL


def technical_features(prices):
    close, volume = prices["Close"], prices["Volume"]
    ret = close.pct_change(fill_method=None)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    sma50, sma200 = close.rolling(50).mean(), close.rolling(200).mean()
    macd = close.ewm(span=12).mean() - close.ewm(span=26).mean()
    log_vol = np.log(volume.replace(0, np.nan))
    feats = {f"mom_{n}": close / close.shift(n) - 1 for n in (5, 21, 63, 126, 252)}
    feats.update({
        "vol_21": ret.rolling(21).std(),
        "vol_63": ret.rolling(63).std(),
        "rsi_14": 100 - 100 / (1 + gain / loss),
        "px_sma_50": close / sma50 - 1,
        "sma_50_200": sma50 / sma200 - 1,
        "macd": macd / close,
        "volume_z": (log_vol - log_vol.rolling(63).mean()) / log_vol.rolling(63).std(),
        "range_21": ((prices["High"] - prices["Low"]) / close).rolling(21).mean(),
    })
    return feats


def fundamental_features(fundamentals, index, tickers):
    """Daily ratios, each value visible only from its filing date onward."""
    out = {name: pd.DataFrame(np.nan, index=index, columns=tickers) for name in FUNDAMENTAL}
    for ticker, group in fundamentals.groupby("ticker"):
        if ticker not in tickers:
            continue
        values = group.pivot_table(index="end", columns="concept", values="val").sort_index()
        values = values.reindex(columns=["revenue", "net_income", "assets", "equity"])
        filed = group.groupby("end")["filed"].max().reindex(values.index)
        equity = values["equity"].where(values["equity"] > 0)
        ratios = pd.DataFrame({
            "roe": values["net_income"] / equity,
            "net_margin": values["net_income"] / values["revenue"],
            "equity_ratio": values["equity"] / values["assets"],
            "revenue_growth": values["revenue"].pct_change(fill_method=None),
            "earnings_growth": values["net_income"].diff() / values["net_income"].shift().abs(),
        }).replace([np.inf, -np.inf], np.nan)
        ratios.index = pd.DatetimeIndex(filed)
        ratios = ratios[~ratios.index.duplicated(keep="last")].sort_index()
        daily = ratios.reindex(ratios.index.union(index)).ffill().reindex(index)
        for name in FUNDAMENTAL:
            out[name][ticker] = daily[name]
    return out


def build_panel(prices, fundamentals, tickers):
    """Return (features ranked to [-0.5, 0.5], forward HORIZON-day return) keyed by (date, ticker)."""
    prices = {k: v[tickers] for k, v in prices.items()}
    feats = technical_features(prices)
    feats.update(fundamental_features(fundamentals, prices["Close"].index, tickers))
    listed = prices["Close"].notna() & feats["mom_126"].notna()
    ranked = {
        name: (feats[name].where(listed).rank(axis=1, pct=True) - 0.5).where(listed)
        for name in FEATURES
    }
    X = pd.concat({k: v.stack(future_stack=True) for k, v in ranked.items()}, axis=1)
    X = X[listed.stack(future_stack=True).values].fillna(0.0)
    X.index.names = ["date", "ticker"]
    close = prices["Close"]
    forward = (close.shift(-HORIZON) / close - 1).stack(future_stack=True)
    forward.index.names = ["date", "ticker"]
    return X.astype("float32"), forward.reindex(X.index)
