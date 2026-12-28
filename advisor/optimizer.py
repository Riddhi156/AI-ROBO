"""Long-only mean-variance optimiser in pure NumPy (same code in backtest and in production)."""
import numpy as np

# Risk profile -> portfolio constraints. "moderate" is filled from the tuned parameters.
PROFILES = {
    "conservative": {"risk_aversion": 12.0, "max_weight": 0.08, "top_n": 25},
    "moderate": {"risk_aversion": 5.0, "max_weight": 0.10, "top_n": 15},
    "aggressive": {"risk_aversion": 2.0, "max_weight": 0.20, "top_n": 10},
}
BASE_RETURN = 0.08  # prior annual equity return
TILT = 0.06         # annual return tilt per unit of signal z-score


def expected_returns(scores):
    """Turn model scores into annualised expected returns around the market prior."""
    scores = np.asarray(scores, float)
    std = scores.std()
    z = (scores - scores.mean()) / std if std > 1e-12 else np.zeros_like(scores)
    return BASE_RETURN + TILT * np.clip(z, -3, 3)


def project_capped_simplex(v, cap):
    """Closest point to v with sum(w) == 1 and 0 <= w <= cap."""
    lo, hi = v.min() - cap, v.max()
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.clip(v - mid, 0, cap).sum() > 1:
            lo = mid
        else:
            hi = mid
    w = np.clip(v - hi, 0, cap)
    return w / w.sum()


def optimise(mu, cov, risk_aversion, max_weight, iterations=500):
    """Maximise mu'w - risk_aversion/2 * w'cov w by projected gradient ascent."""
    n = len(mu)
    cap = max(max_weight, 1.0 / n)
    step = 1.0 / (risk_aversion * np.linalg.eigvalsh(cov)[-1] + 1e-9)
    w = np.full(n, 1.0 / n)
    for _ in range(iterations):
        new = project_capped_simplex(w + step * (mu - risk_aversion * cov @ w), cap)
        if np.abs(new - w).max() < 1e-7:
            return new
        w = new
    return w


def build_portfolio(scores, cov, risk_aversion, max_weight, top_n):
    """Weights (full length) over the top_n highest-scoring names."""
    scores = np.asarray(scores, float)
    pick = np.argsort(-scores)[:top_n]
    mu = expected_returns(scores)[pick]
    weights = np.zeros(len(scores))
    weights[pick] = optimise(mu, cov[np.ix_(pick, pick)], risk_aversion, max_weight)
    weights[weights < 0.005] = 0
    return weights / weights.sum()


def covariance(returns, shrink=0.2):
    """Annualised covariance of daily returns, shrunk toward its diagonal."""
    r = np.nan_to_num(np.asarray(returns, float))
    cov = np.cov(r, rowvar=False) * 252
    return (1 - shrink) * cov + shrink * np.diag(np.diag(cov))
