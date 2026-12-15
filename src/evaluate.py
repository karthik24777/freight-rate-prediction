"""Time-based backtests, plus unseen-city and random-split checks."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from model import Baseline, BoostedModel, HybridModel, StructuredModel, clean, daily_market, load

OUT = Path(__file__).resolve().parents[1] / "results"
MODELS = {
    "Baseline (equipment median)": Baseline,
    "Gradient boosting + quote_signal": lambda: BoostedModel(quote_signal=True),
    "Gradient boosting": BoostedModel,
    "Structured ridge": StructuredModel,
    "Hybrid (final)": HybridModel,
}
SELECTION_FOLDS = [("Mar-Apr", "2025-03-01", "2025-05-01"),
                   ("May-Jun", "2025-05-01", "2025-07-01"),
                   ("Jul-Aug", "2025-07-01", "2025-09-01")]
HOLDOUT = [("Sep-Oct (holdout)", "2025-09-01", "2025-11-01")]


def metrics(actual, pred):
    err = np.abs(pred - actual)
    pct = err / actual
    # Rows off by more than 25% of the prediction are treated as corrupted labels.
    ok = np.abs(actual / pred - 1) < 0.25
    return {"MAE": err.mean(), "MAPE %": 100 * pct.mean(), "RMSE": np.sqrt((err**2).mean()),
            "MAE clean": err[ok].mean(), "MAPE clean %": 100 * pct[ok].mean()}


def main():
    OUT.mkdir(exist_ok=True)
    raw = load("train_test")
    data = clean(raw, daily_market(raw))
    rows = []

    for fold, start, end in SELECTION_FOLDS + HOLDOUT:
        train = data[data.date < start]
        test = data[(data.date >= start) & (data.date < end)]
        for name, make in MODELS.items():
            pred = make().fit(train).predict(test)
            rows.append({"check": "time", "fold": fold, "model": name, **metrics(test.posted_rate.to_numpy(), pred)})

        # Unseen cities: hide 8 cities from training, score only loads touching them.
        cities = np.array(sorted(set(data.pickup)))
        for seed in range(3):
            hidden = set(np.random.default_rng(seed).choice(cities, 8, replace=False))
            tr = train[~(train.pickup.isin(hidden) | train.delivery.isin(hidden))]
            te = test[test.pickup.isin(hidden) | test.delivery.isin(hidden)]
            for name, make in MODELS.items():
                pred = make().fit(tr).predict(te)
                rows.append({"check": "unseen city", "fold": fold, "model": name, **metrics(te.posted_rate.to_numpy(), pred)})

    # A random split, shown only to demonstrate why it is misleading here.
    train, test = train_test_split(data, test_size=0.2, random_state=0)
    for name, make in MODELS.items():
        pred = make().fit(train).predict(test)
        rows.append({"check": "random", "fold": "random 80/20", "model": name, **metrics(test.posted_rate.to_numpy(), pred)})

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "backtest_folds.csv", index=False)
    res["set"] = np.where(res.fold.str.contains("holdout"), "holdout",
                          np.where(res.check == "random", "random", "selection"))
    summary = res.groupby(["check", "set", "model"])[["MAE", "MAPE %", "RMSE", "MAE clean", "MAPE clean %"]].mean()
    summary.to_csv(OUT / "backtest_summary.csv")
    print(summary.round(2).to_string())
    print(res[res.check == "time"].pivot(index="model", columns="fold", values="MAPE clean %").round(2).to_string())


if __name__ == "__main__":
    main()
