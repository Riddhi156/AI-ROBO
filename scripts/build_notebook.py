"""Generate notebooks/robo_advisor.ipynb and execute it so outputs are saved."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md, new_notebook

ROOT = Path(__file__).resolve().parents[1]

cells = [
    md("# AI-Powered Robo Advisor\n"
       "Data → features → model comparison → parameter tuning → backtest → deployment artifact.\n\n"
       "The implementation lives in `robo/` (research) and `advisor/` (production, NumPy only) so "
       "that this notebook and the deployed app run the same code."),
    code("import inspect, sys, warnings\nfrom pathlib import Path\n"
         "sys.path.insert(0, str(Path.cwd().parent))\n"
         "import pandas as pd\nimport matplotlib.pyplot as plt\n%matplotlib inline\n"
         "from advisor import chat, optimizer, service\n"
         "from robo import backtest, features, models, pipeline\n"
         "def show(f): print(inspect.getsource(f))"),
    md("## 1. Data\nDaily OHLCV from Yahoo Finance and annual fundamentals for 50 companies."),
    code("d = pipeline.load()\nclose = d['close']\n"
         "print('prices:', close.shape, close.index[0].date(), '→', close.index[-1].date())\n"
         "f = d['fundamentals']\n"
         "print('fundamentals:', f.source.iloc[0], '|', f.ticker.nunique(), 'companies |', "
         "f.end.min().date(), '→', f.end.max().date())\nclose.tail(3).iloc[:, :8]"),
    md("## 2. Features and target\nTechnical indicators plus financial ratios, ranked across stocks "
       "each day. The target is whether a stock beats the median of the 50 over the next 21 "
       "trading days. A ratio is only visible after its (assumed) filing date."),
    code("show(features.technical_features)\nshow(models.make_labels)\n"
         "print(d['X'].shape)\nd['X'].tail(3).T"),
    md("## 3. Model comparison (walk-forward)\nEach January the model is refit on the past only, "
       "with a gap so no training label overlaps the year being predicted. 2017–2021 is used to "
       "choose; 2022 onward is held out."),
    code("show(models.walk_forward)\nscores, table, returns = pipeline.compare_models(d)\n"
         "table.set_index(['period', 'model']).sort_index().round(3)"),
    code("name = pipeline.best_model(table)\nprint('Chosen on validation rank correlation:', name)"),
    md("## 4. Portfolio optimisation and parameter tuning\nLong-only mean-variance weights over the "
       "highest-scoring stocks. Risk aversion, position cap, number of stocks and rebalance "
       "frequency are grid searched on validation data only."),
    code("show(optimizer.optimise)\nshow(backtest.run_backtest)\n"
         "params, grid = pipeline.tune(d, scores[name])\nprint(params)\ngrid.head(10).round(3)"),
    md("## 5. Strategy vs actual returns"),
    code("d['scores'] = scores[name]\nfinal = backtest.run_backtest(scores[name], close, **params)\n"
         "_ = pipeline.make_plots(d, returns, final)\nplt.show()"),
    code("bench = pipeline.benchmarks(d, final.index)\n"
         "pd.DataFrame({(label, period): backtest.performance(part(r), d['spy'])\n"
         "              for label, r in {'Strategy': final, **bench}.items()\n"
         "              for period, part in [('validation', pipeline.validation), "
         "('test', pipeline.holdout)]}).T.round(3)"),
    md("**Reading the result.** On the held-out period the strategy returns more than the S&P 500, "
       "but an equal-weight basket of the same 50 stocks matches its return with much less risk. "
       "Most of the edge over the index comes from the stock list (today's winners, chosen with "
       "hindsight), not from the model."),
    md("## 6. Export for deployment and try the product"),
    code("snapshot = pipeline.export_snapshot(d, name, params, table, final)\n"
         "service.snapshot.cache_clear()\n"
         "pd.DataFrame(service.portfolio(10_000, 'moderate')['holdings'])"),
    code("for message in ['Why NVDA?', 'How has the strategy performed?',\n"
         "                'Execute a paper trade of $5,000, aggressive']:\n"
         "    print('>', message); print(chat.respond(message), end='\\n\\n')"),
]

nb = new_notebook(cells=cells, metadata={"kernelspec": {
    "name": "python3", "display_name": "Python 3", "language": "python"}})
out = ROOT / "notebooks" / "robo_advisor.ipynb"
out.parent.mkdir(exist_ok=True)
NotebookClient(nb, timeout=1200, resources={"metadata": {"path": str(out.parent)}}).execute()
nbformat.write(nb, out)
print("Wrote", out)
