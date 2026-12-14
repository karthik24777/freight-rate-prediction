# Freight Rate Prediction

Predicts the posted rate for freight loads, trained on January-October 2025 and applied to November-December 2025.

## Run

Put the challenge files `train_test.csv`, `validation.csv` and `validation_predictions_template.csv` in `data/`, then:

```bash
python -m pip install -r requirements.txt
python src/evaluate.py   # backtests, about 2-3 minutes, writes results/
python src/predict.py    # writes validation_predictions.csv and the December inputs
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Layout

| Path | Contents |
|---|---|
| `src/model.py` | Cleaning, features and models |
| `src/evaluate.py` | Time-based backtests, unseen-city test, random-split comparison |
| `src/predict.py` | Final training and prediction |
| `results/` | Backtest metrics |
| `validation_predictions.csv` | 12,000 predictions |
| `scorer_results/candidate_december.png` | December chart from `score.py` |

## Approach in brief

- The target is modelled as log(rate per mile).
- `quote_signal` is excluded: its relationship with price flips sign from month to month and vanishes in November-December.
- Validation is time-based (train on the past, test on the next two months), with September-October as a holdout.
- Final model: robust ridge regression plus a small gradient-boosted correction.
- Holdout error on non-corrupted loads: 1.56% MAPE (baseline 7.13%).
