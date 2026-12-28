"""Periodic-rebalance backtest with trading costs and a one-day execution delay."""
import numpy as np
import pandas as pd

from advisor.optimizer import build_portfolio, covariance

COST = 0.001  # 10 bps per unit of turnover
COV_WINDOW = 252


def run_backtest(scores, close, risk_aversion, max_weight, top_n, rebalance, cost=COST):
    """Daily strategy returns. Weights chosen at day t's close trade at t+1's close."""
    returns = close.pct_change(fill_method=None)
    table = scores.unstack("ticker").reindex(columns=close.columns)
    days = returns.index[returns.index >= table.index[0]]
    held = np.zeros(len(close.columns))
    target, out = None, []
    for i, day in enumerate(days):
        r = np.nan_to_num(returns.loc[day].values)
        gross = float(held @ r)
        held = held * (1 + r) / (1 + gross)  # weights drift with prices
        fee = 0.0
        if target is not None:  # execute yesterday's decision at today's close
            fee = cost * np.abs(target - held).sum()
            held, target = target, None
        out.append(gross - fee)
        if i % rebalance == 0 and day in table.index:
            row = table.loc[day]
            valid = np.flatnonzero(row.notna().values)
            window = returns.loc[:day].iloc[-COV_WINDOW:, valid]
            weights = np.zeros(len(close.columns))
            weights[valid] = build_portfolio(row.values[valid], covariance(window),
                                             risk_aversion, max_weight, top_n)
            target = weights
    return pd.Series(out, index=days, name="strategy")


def performance(returns, benchmark=None):
    r = returns.dropna()
    wealth = (1 + r).cumprod()
    years = len(r) / 252
    stats = {
        "total_return": float(wealth.iloc[-1] - 1),
        "cagr": float(wealth.iloc[-1] ** (1 / years) - 1),
        "volatility": float(r.std() * np.sqrt(252)),
        "sharpe": float(r.mean() / r.std() * np.sqrt(252)),  # zero risk-free rate
        "max_drawdown": float((wealth / wealth.cummax().clip(lower=1) - 1).min()),
    }
    if benchmark is not None:
        b = benchmark.reindex(r.index).fillna(0)
        stats["beta"] = float(r.cov(b) / b.var())
        stats["excess_cagr"] = stats["cagr"] - float((1 + b).prod() ** (1 / years) - 1)
    return stats
