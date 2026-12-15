"""Train on all labelled data and write the validation and December predictions."""
import pandas as pd

from model import DATA, HybridModel, clean, daily_market, load


def main():
    train, valid = load("train_test"), load("validation")
    market = daily_market(train, valid)
    model = HybridModel().fit(clean(train, market))
    print(f"Trained on {model.kept_.sum():,} loads; set aside {(~model.kept_).sum():,} corrupted labels.")

    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    pred = pd.Series(model.predict(clean(valid, market)), index=valid.load_id)
    template["predicted_rate"] = template.load_id.map(pred).round(2)
    assert template.predicted_rate.notna().all()
    template.to_csv(DATA.parent / "validation_predictions.csv", index=False)

    # The December file has no coordinates or market_index: take coordinates from
    # the city list and the market index from that day's loads in validation.csv.
    path = DATA / "december_chart_inputs.csv"
    chart = pd.read_csv(path)
    rows = chart.assign(date=pd.to_datetime(chart.date))
    for side in ("pickup", "delivery"):
        coords = train.drop_duplicates(side).set_index(side)[[f"{side}_lat", f"{side}_lon"]]
        rows = rows.join(coords, on=side)
    rows["market_index"] = rows.date.map(market)
    assert rows.market_index.notna().all()
    chart["predicted_rate"] = model.predict(clean(rows, market)).round(2)
    chart.to_csv(path, index=False)
    print(chart[["date", "predicted_rate"]].iloc[::3].to_string(index=False))


if __name__ == "__main__":
    main()
