"""Train the final model on all of Jan-Oct and write the submission files.

Outputs
- validation_predictions.csv                       load_id,predicted_rate for all 12,000 validation loads
- data/december_chart_inputs.csv                   the 31 fixed December rows with predicted_rate filled in
- artifacts/validation_predictions_with_intervals.csv  same predictions + 80/90/95% prediction intervals
- artifacts/model_summary.json                     fitted time component and interval widths
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .backtest import ARTIFACTS, FINAL, MATCHED
from .data import (DECEMBER_PATH, ROOT, TRAIN_PATH, VALIDATION_PATH, Cleaner, city_lookup, daily_market,
                   flag_bad_labels, load_december, load_template, load_train, load_validation)
from .model import RAMP_KNOTS, BlendModel
from .progress import info, step, timed

COVERAGES = (0.80, 0.90, 0.95)
STEPS = 6


def interval_widths() -> dict:
    """Split-conformal style widths: quantiles of |log(actual/pred)| from the matched backtest folds.

    The backtest folds are true out-of-time forecasts with the same horizon as the real task, so their
    residuals are an honest calibration set. Run `python -m src.backtest` first to refresh them.
    """
    path = ARTIFACTS / "backtest_residuals_final.csv"
    if not path.exists():
        return {}
    r = pd.read_csv(path)
    r = r[r.test.isin(MATCHED) & ~r.bad_label]
    return {f"{int(c*100)}": float(np.quantile(np.abs(r.log_ratio), c)) for c in COVERAGES}


def _span(df):
    return f"{df.date.min():%b %d} - {df.date.max():%b %d %Y}"


def main() -> None:
    t0 = time.perf_counter()
    ARTIFACTS.mkdir(exist_ok=True)

    # ---- 1. load ------------------------------------------------------------------------------
    step(1, STEPS, "Loading data")
    raw_train, raw_val, raw_dec = load_train(), load_validation(), load_december()
    info(f"{TRAIN_PATH.name:<28} {len(raw_train):>7,} labelled loads   {_span(raw_train)}")
    info(f"{VALIDATION_PATH.name:<28} {len(raw_val):>7,} loads to predict  {_span(raw_val)}")
    info(f"{DECEMBER_PATH.name:<28} {len(raw_dec):>7,} chart rows        {_span(raw_dec)}")

    # ---- 2. clean ---------------------------------------------------------------------------
    step(2, STEPS, "Cleaning")
    cleaner = Cleaner(cities=city_lookup(raw_train, raw_val), daily=daily_market(raw_train, raw_val)).fit(raw_train)
    train, validation, december = cleaner.transform(raw_train), cleaner.transform(raw_val), cleaner.transform(raw_dec)
    train["bad_label"] = flag_bad_labels(raw_train)
    info(f"negative weights flipped    train {(raw_train.weight < 0).sum():>4}   validation {(raw_val.weight < 0).sum():>4}")
    info(f"missing weights filled      train {raw_train.weight.isna().sum():>4}   validation {raw_val.weight.isna().sum():>4}")
    info(f"missing market_index filled train {raw_train.market_index.isna().sum():>4}   validation {raw_val.market_index.isna().sum():>4}")
    info(f"corrupted rates removed     {train.bad_label.sum():>4} ({train.bad_label.mean():.2%}) -> training on {(~train.bad_label).sum():,} loads")
    new_cities = sorted((set(raw_val.pickup) | set(raw_val.delivery)) - (set(raw_train.pickup) | set(raw_train.delivery)))
    info(f"cities only in validation   {len(new_cities)}: {', '.join(new_cities)}")
    info("December chart rows         coordinates + daily market values added")

    # ---- 3. train ---------------------------------------------------------------------------
    step(3, STEPS, "Training the model (Jan - Oct 2025)")
    daily = daily_market(train, validation)
    model = BlendModel(verbose=True).fit(train, daily)
    info(f"Blend: {model.w_lgbm:.0%} LightGBM + {1 - model.w_lgbm:.0%} Ridge")

    # ---- 4. validation predictions ------------------------------------------------------
    step(4, STEPS, "Predicting validation loads (Nov - Dec 2025)")
    with timed(f"{len(validation):,} loads predicted"):
        pred = pd.Series(model.predict(validation), index=validation["load_id"])
    template = load_template()
    template["predicted_rate"] = template["load_id"].map(pred).round(2)
    assert template["predicted_rate"].notna().all() and (template["predicted_rate"] > 0).all()
    touches_new = (validation.pickup.isin(new_cities) | validation.delivery.isin(new_cities)).sum()
    rpm = pred.to_numpy() / validation.distance.to_numpy()
    info(f"predicted rate   min ${pred.min():,.0f}   median ${pred.median():,.0f}   max ${pred.max():,.0f}")
    info(f"rate per mile    median ${np.median(rpm):.2f}   ({touches_new:,} loads touch a new city)")
    by_month = pred.groupby(validation.date.dt.month.to_numpy()).mean()
    info("mean by month    " + "   ".join(f"{pd.Timestamp(2025, m, 1):%b}: ${v:,.0f}" for m, v in by_month.items()))

    # ---- 5. December chart -----------------------------------------------------------------
    step(5, STEPS, "Predicting the fixed December chart (Lexington -> Fort Wayne, 360 mi, Dry Van)")
    raw_dec["predicted_rate"] = np.round(model.predict(december), 2)
    d = raw_dec.set_index(raw_dec.date.dt.day).predicted_rate
    info(f"Dec 1 ${d.iloc[0]:,.0f}  ->  Dec 31 ${d.iloc[-1]:,.0f}   (low ${d.min():,.0f} on Dec {d.idxmin()}, high ${d.max():,.0f} on Dec {d.idxmax()})")

    # ---- 6. write files ------------------------------------------------------------------------
    step(6, STEPS, "Writing files")
    template[["load_id", "predicted_rate"]].to_csv(ROOT / "validation_predictions.csv", index=False)
    info("validation_predictions.csv                         12,000 rows: load_id,predicted_rate")

    widths = interval_widths()
    out = template.copy()
    for cov, w in widths.items():
        out[f"lower_{cov}"] = (out.predicted_rate * np.exp(-w)).round(2)
        out[f"upper_{cov}"] = (out.predicted_rate * np.exp(w)).round(2)
    out.to_csv(ARTIFACTS / "validation_predictions_with_intervals.csv", index=False)
    if widths:
        info("artifacts/validation_predictions_with_intervals.csv  " +
             "  ".join(f"{k}%: +/-{100*(np.exp(w)-1):.1f}%" for k, w in widths.items()))
    else:
        info("(no intervals: run `python -m src.backtest` first)")

    dec_out = raw_dec.copy()
    dec_out["date"] = dec_out["date"].dt.strftime("%Y-%m-%d")
    dec_out.to_csv(DECEMBER_PATH, index=False)
    info("data/december_chart_inputs.csv                     31 rows with predicted_rate")

    qt = model.lgbm.qtime
    summary = {
        "train_rows_used": int((~train.bad_label).sum()),
        "bad_labels_dropped": int(train.bad_label.sum()),
        "quarter_levels_log": {k: round(float(v), 4) for k, v in qt.levels.items()},
        "market_coef_log": round(float(qt.market_coef), 4),
        "ramp_knots_days": list(RAMP_KNOTS),
        "ramp_coef_log": [round(float(c), 4) for c in qt.ramp_coef],
        "ramp_at_quarter_end_pct": round(100 * (np.exp(qt.ramp_coef.sum()) - 1), 2),
        "interval_half_width_log": widths,
        "validation_pred_mean": round(float(pred.mean()), 2),
        "december_pred_min_max": [float(raw_dec.predicted_rate.min()), float(raw_dec.predicted_rate.max())],
    }
    (ARTIFACTS / "model_summary.json").write_text(json.dumps(summary, indent=2))
    info("artifacts/model_summary.json                       fitted parameters")

    bt = ARTIFACTS / "backtest_results.csv"
    if bt.exists():
        r = pd.read_csv(bt)
        r = r[(r.variant == FINAL) & r.test.isin(MATCHED)]
        print(f"\nExpected accuracy (from the date-based backtest): {r['MAPE%'].mean():.2f}% MAPE, "
              f"median {r['MedAPE%'].mean():.2f}%")
    print(f"Done in {time.perf_counter() - t0:.0f}s. Next: python score.py --predictions validation_predictions.csv "
          f"--december-predictions data/december_chart_inputs.csv")


if __name__ == "__main__":
    main()
