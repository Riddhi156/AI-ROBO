# AI-Powered Robo Advisor

A robo advisor for 50 large US companies: machine-learning stock ranking, portfolio
optimisation, paper trading and a chatbot, deployed as a static page plus Python serverless
functions on Vercel.

> Educational project. Not investment advice. All trades are simulated.

## Findings

**The strategy did not beat the simplest benchmark on a risk-adjusted basis.**

Held-out test, 2022-01-01 to 2026-12-28, after 10 bps trading costs:

| | Return a year | Volatility | Sharpe | Worst fall |
|---|---|---|---|---|
| Strategy (tuned) | 17.7% | 24.7% | 0.78 | -30.8% |
| S&P 500 (SPY) | 10.7% | 17.6% | 0.67 | -24.5% |
| Equal-weight 50 | 18.3% | 17.4% | 1.05 | -23.6% |

![Cumulative returns](reports/cumulative_returns.png)
![Test period](reports/cumulative_returns_test.png)

The gap over the S&P 500 mostly reflects the stock list, not the model (see Limitations).

## Model comparison

Walk-forward, refit each January, default portfolio settings. AUC and IC (mean daily rank
correlation with the next 21-day return) measure prediction; Sharpe measures the portfolio.

| Model | Val. AUC | Val. IC | Val. Sharpe | Test AUC | Test IC | Test Sharpe |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.511 | 0.031 | 1.13 | 0.511 | 0.027 | 0.65 |
| Random Forest | 0.511 | 0.033 | 1.17 | 0.519 | 0.038 | 0.85 |
| Gradient Boosting | 0.511 | 0.030 | 1.11 | 0.517 | 0.030 | 1.07 |
| XGBoost | 0.511 | 0.028 | 1.06 | 0.513 | 0.026 | 0.87 |
| **Neural Network** | 0.515 | 0.037 | 1.03 | 0.517 | 0.042 | 0.71 |

![Model comparison](reports/model_comparison.png)

- Every model is only slightly better than a coin flip (AUC about 0.51), and the differences
  between them are too small to be meaningful.
- The Neural Network was chosen on validation IC (2017–2021). Gradient Boosting did better on the
  test period, but switching after seeing that would be fitting to the test data.

## Parameter tuning

Grid over risk aversion (2, 5, 10), position cap (10%, 20%), number of stocks (10, 15, 25) and
rebalance interval (21, 63 days), scored by validation Sharpe. Chosen: risk aversion 2, cap 10%,
15 stocks, monthly. Full grid: `reports/parameter_tuning.csv`. Validation Sharpe rose only from a
default 1.03 to 1.16, and fell to 0.78 on the test period.

| Risk profile | Test return a year | Volatility | Sharpe |
|---|---|---|---|
| Conservative | 13.7% | 18.5% | 0.78 |
| Moderate (tuned) | 17.7% | 24.7% | 0.78 |
| Aggressive | 15.8% | 26.4% | 0.69 |

## Limitations

- **Survivorship bias.** The 50 companies are today's largest, picked with hindsight. This
  inflates every backtest here, including the equal-weight benchmark.
- **Short fundamentals history.** The included run uses Yahoo Finance, which covers about five
  years, so ratios are blank before late 2022 and add nothing to the validation period. Yahoo also
  has no filing dates (75 days after year end is assumed) and may show restated figures. Set
  `SEC_USER_AGENT` to use SEC EDGAR, which has longer history and real filing dates.
- Sharpe assumes a zero risk-free rate. No taxes, slippage or market impact.
- The model snapshot is static until you retrain and redeploy.

## Architecture

```
Yahoo Finance / SEC ─► robo/ (offline training) ─► artifacts/snapshot.json
                                                          │
Browser ─► public/ ─► api/*.py (Vercel Functions) ─► advisor/ (NumPy only)
Dialogflow ES ─► api/dialogflow ─────────────────────────┘
```

| Path | Contents |
|---|---|
| `notebooks/robo_advisor.ipynb` | Full implementation walk-through with outputs |
| `robo/` | Data, features, models, backtest, pipeline |
| `advisor/` | Optimiser, portfolio service, paper trading, chat logic |
| `api/` | Serverless functions |
| `public/` | Web interface and chat |
| `cloud/aws_lambda.py` | Optional Amazon Lex V2 handler (not deployed or tested on AWS) |

## Run locally

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\pip install -r requirements-train.txt
```
```powershell
.venv\Scripts\python scripts\dev_server.py
```

Open http://localhost:3000. Retrain with `python scripts/train.py --refresh`, rebuild the notebook
with `python scripts/build_notebook.py`, and test with `python -m unittest discover -s tests`.

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/portfolio?amount=10000&risk=moderate` | Optimised portfolio |
| `POST /api/trade` `{"risk","cash","holdings"}` | Simulated orders to reach the target |
| `GET /api/insights[?ticker=AAPL]` | Performance, or one stock |
| `POST /api/chat` `{"message"}` | Chat reply |
| `POST /api/dialogflow` | Dialogflow webhook |

Deployment steps: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).
