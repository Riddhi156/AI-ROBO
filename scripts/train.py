"""Retrain everything and rewrite artifacts/ and reports/. Pass --refresh to re-download data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")

from robo import backtest, data, pipeline  # noqa: E402

if "--refresh" in sys.argv:
    data.load_prices(refresh=True)
    data.load_fundamentals(refresh=True)

d = pipeline.load()
scores, table, returns = pipeline.compare_models(d)
print(table.round(3).to_string(index=False))
name = pipeline.best_model(table)
params, grid = pipeline.tune(d, scores[name])
print("\nChosen model:", name, "\nTuned parameters:", params)
print(grid.head(5).round(3).to_string(index=False))
d["scores"] = scores[name]
final = backtest.run_backtest(scores[name], d["close"], **params)
pipeline.make_plots(d, returns, final)
snapshot = pipeline.export_snapshot(d, name, params, table, final)
table.to_csv(pipeline.REPORTS / "model_comparison.csv", index=False)
grid.to_csv(pipeline.REPORTS / "parameter_tuning.csv", index=False)
for label, periods in snapshot["performance"].items():
    print(label, {p: {k: round(v, 3) for k, v in m.items()} for p, m in periods.items()})
