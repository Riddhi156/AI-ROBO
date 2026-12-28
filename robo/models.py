"""Walk-forward training and comparison of several classifiers."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from robo.features import HORIZON

SEED = 42
TRAIN_STEP = 5  # sample every 5th day: daily labels overlap almost completely

MODELS = {
    "Logistic Regression": lambda: LogisticRegression(alpha=20.0, max_iter=2000),
    "Random Forest": lambda: RandomForestClassifier(
        n_estimators=300, max_depth=4, min_samples_leaf=200, random_state=SEED, n_jobs=-1),
    "Gradient Boosting": lambda: HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.02, max_iter=200, min_samples_leaf=200,
        random_state=SEED),
    "XGBoost": lambda: XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.02, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=50, random_state=SEED, n_jobs=4),
    "Neural Network": lambda: MLPClassifier(
        hidden_layer_sizes=(32, 16), alpha=1.0, batch_size=512, max_iter=60,
        early_stopping=True, random_state=SEED),
}


def make_labels(forward):
    """1 if the stock beats the cross-sectional median over the next HORIZON days."""
    median = forward.groupby(level="date").transform("median")
    return (forward > median).astype(float).where(forward.notna())


def training_dates(dates, before):
    """Sampled dates whose label window has fully closed before `before`."""
    past = dates[dates < before]
    return past[:-(HORIZON + 1)][::TRAIN_STEP]


def walk_forward(X, y, factory, first_year):
    """Out-of-sample scores: refit each January on an expanding window."""
    dates = X.index.get_level_values("date")
    unique = pd.DatetimeIndex(dates.unique()).sort_values()
    scores = []
    for year in range(first_year, unique[-1].year + 1):
        train_dates = training_dates(unique, pd.Timestamp(year, 1, 1))
        train = dates.isin(train_dates) & y.notna().values
        test = dates.year == year
        model = factory().fit(X[train].values, y[train].values)
        scores.append(pd.Series(model.predict_proba(X[test].values)[:, 1], index=X[test].index))
    return pd.concat(scores)


def classification_metrics(scores, y, forward):
    """AUC, accuracy and mean daily rank correlation (information coefficient)."""
    known = y.reindex(scores.index).notna()
    s, t, f = scores[known], y.reindex(scores.index)[known], forward.reindex(scores.index)[known]
    ranks = pd.DataFrame({"s": s, "f": f}).groupby(level="date").rank()
    ic = ranks.groupby(level="date").apply(lambda g: np.corrcoef(g["s"], g["f"])[0, 1])
    return {"auc": roc_auc_score(t, s), "accuracy": accuracy_score(t, s > 0.5),
            "ic": float(ic.mean())}
