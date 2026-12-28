"""End-to-end pipeline shared by scripts/train.py and the notebook."""
import itertools
import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from advisor.optimizer import PROFILES, covariance
from advisor.universe import UNIVERSE
from robo import backtest, data, features, models

ROOT = data.ROOT
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"
FIRST_YEAR = 2017                # first out-of-sample year
TEST_START = "2022-01-01"        # everything from here is untouched until the final report
DEFAULTS = {"risk_aversion": 5.0, "max_weight": 0.10, "top_n": 15, "rebalance": 21}
GRID = {"risk_aversion": [2.0, 5.0, 10.0], "max_weight": [0.10, 0.20],
        "top_n": [10, 15, 25], "rebalance": [21, 63]}


def load():
    prices = data.load_prices()
    fundamentals = data.load_fundamentals()
    tickers = list(UNIVERSE)
    X, forward = features.build_panel(prices, fundamentals, tickers)
    close = prices["Close"]
    return {"prices": prices, "fundamentals": fundamentals, "X": X, "forward": forward,
            "y": models.make_labels(forward), "close": close[tickers],
            "spy": close[data.BENCHMARK].pct_change(fill_method=None)}


def benchmarks(d, index):
    """What the strategy is compared against: SPY and an equal-weight 50-stock basket."""
    equal = d["close"].pct_change(fill_method=None).mean(axis=1)
    return {"S&P 500 (SPY)": d["spy"].reindex(index), "Equal-weight 50": equal.reindex(index)}


def validation(series):
    return series[series.index < TEST_START]


def holdout(series):
    return series[series.index >= TEST_START]


def compare_models(d):
    """Walk-forward every model; return scores, metrics table and strategy returns."""
    scores, returns, rows = {}, {}, []
    for name, factory in models.MODELS.items():
        s = models.walk_forward(d["X"], d["y"], factory, FIRST_YEAR)
        r = backtest.run_backtest(s, d["close"], **DEFAULTS)
        scores[name], returns[name] = s, r
        dates = s.index.get_level_values("date")
        for period, mask, part in [("validation", dates < TEST_START, validation(r)),
                                   ("test", dates >= TEST_START, holdout(r))]:
            rows.append({"model": name, "period": period,
                         **models.classification_metrics(s[mask], d["y"], d["forward"]),
                         **backtest.performance(part, d["spy"])})
    return scores, pd.DataFrame(rows), returns


def best_model(table):
    """Chosen on validation rank correlation only, never on the test period."""
    v = table[table.period == "validation"]
    return v.loc[v.ic.idxmax(), "model"]


def tune(d, scores):
    """Grid search portfolio parameters on the validation period only."""
    early = scores[scores.index.get_level_values("date") < TEST_START]
    close = d["close"][d["close"].index < TEST_START]
    rows = []
    for combo in itertools.product(*GRID.values()):
        params = dict(zip(GRID, combo))
        r = backtest.run_backtest(early, close, **params)
        rows.append({**params, **backtest.performance(r, d["spy"])})
    table = pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)
    best = {k: table.loc[0, k].item() for k in GRID}
    return best, table


def plot_cumulative(series, title, path, split=True):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for label, r in series.items():
        ax.plot((1 + r.fillna(0)).cumprod() - 1, label=label,
                linewidth=2.2 if label.startswith("Strategy") else 1.3)
    if split:
        ax.axvline(pd.Timestamp(TEST_START), color="grey", linestyle="--", linewidth=1)
        ax.text(pd.Timestamp(TEST_START), ax.get_ylim()[1] * 0.95, "  held-out test →",
                color="grey")
    ax.set_title(title)
    ax.set_ylabel("Cumulative return")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    return fig


def make_plots(d, model_returns, final):
    REPORTS.mkdir(exist_ok=True)
    bench = benchmarks(d, final.index)
    figs = [
        plot_cumulative({"Strategy (tuned)": final, **bench},
                        "Cumulative return: strategy vs actual market",
                        REPORTS / "cumulative_returns.png"),
        plot_cumulative({"Strategy (tuned)": holdout(final),
                         **{k: holdout(v) for k, v in bench.items()}},
                        "Held-out test period: strategy vs actual market",
                        REPORTS / "cumulative_returns_test.png", split=False),
        plot_cumulative({**model_returns, **bench}, "Model comparison (default parameters)",
                        REPORTS / "model_comparison.png"),
    ]
    return figs


def latest_scores(d, name):
    """Refit the chosen model on all closed labels and score the latest date."""
    X, y = d["X"], d["y"]
    dates = X.index.get_level_values("date")
    unique = pd.DatetimeIndex(dates.unique()).sort_values()
    train = dates.isin(models.training_dates(unique, unique[-1])) & y.notna().values
    model = models.MODELS[name]().fit(X[train].values, y[train].values)
    today = X.xs(unique[-1], level="date")
    return pd.Series(model.predict_proba(today.values)[:, 1], index=today.index), today, unique[-1]


def _clean(value, digits=4):
    return None if value is None or not np.isfinite(value) else round(float(value), digits)


def export_snapshot(d, name, params, table, final, path=None):
    """Write the small JSON file that the Vercel functions serve from."""
    scores, today, as_of = latest_scores(d, name)
    tickers = list(scores.index)
    close = d["close"]
    cov = covariance(close[tickers].pct_change(fill_method=None).iloc[-backtest.COV_WINDOW:])
    funds = features.fundamental_features(d["fundamentals"], close.index, list(UNIVERSE))
    bench = benchmarks(d, final.index)

    stocks = {}
    for t in tickers:
        series = close[t].dropna()
        stocks[t] = {
            "name": UNIVERSE[t][0], "sector": UNIVERSE[t][1],
            "price": _clean(series.iloc[-1], 2), "score": _clean(scores[t], 5),
            "return_1m": _clean(series.iloc[-1] / series.iloc[-22] - 1),
            "return_1y": _clean(series.iloc[-1] / series.iloc[-253] - 1),
            "volatility": _clean(np.sqrt(cov[tickers.index(t), tickers.index(t)])),
            "percentiles": {f: int(round((today.loc[t, f] + 0.5) * 100)) for f in features.FEATURES},
            "fundamentals": {f: _clean(funds[f][t].iloc[-1]) for f in features.FUNDAMENTAL},
        }

    profiles = {}
    for risk, config in PROFILES.items():
        config = params if risk == "moderate" else {**config, "rebalance": params["rebalance"]}
        r = backtest.run_backtest(d["scores"], close, **config)
        profiles[risk] = {**config, "test": backtest.performance(holdout(r), d["spy"])}

    curves = pd.DataFrame({"Strategy": final, **bench}).fillna(0)
    weekly = ((1 + curves).cumprod() - 1).resample("W").last().dropna()
    snapshot = {
        "as_of": str(as_of.date()),
        "model": name,
        "params": params,
        "profiles": profiles,
        "fundamentals_source": str(d["fundamentals"]["source"].iloc[0]),
        "test_start": TEST_START,
        "tickers": tickers,
        "cov": np.round(cov, 6).tolist(),
        "stocks": stocks,
        "performance": {
            label: {"validation": backtest.performance(validation(r), d["spy"]),
                    "test": backtest.performance(holdout(r), d["spy"])}
            for label, r in {"Strategy": final, **bench}.items()
        },
        "models": table.round(4).to_dict("records"),
        "curve": {"dates": [str(x.date()) for x in weekly.index],
                  "series": {c: weekly[c].round(4).tolist() for c in weekly}},
    }
    path = path or ARTIFACTS / "snapshot.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(snapshot, separators=(",", ":"), allow_nan=False))
    return snapshot
