"""Train the final model on all of Jan-Oct and write the submission files.

Outputs
- validation_predictions.csv                       load_id,predicted_rate for all 12,000 validation loads
- data/december_chart_inputs.csv                   the 31 fixed December rows with predicted_rate filled in
- artifacts/validation_predictions_with_intervals.csv  same predictions + 80/90/95% prediction intervals
- artifacts/model_summary.json                     fitted time component and interval widths
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .backtest import ARTIFACTS, MATCHED
from .data import DECEMBER_PATH, ROOT, daily_market, load_clean, load_template, load_december
from .model import BlendModel, RAMP_KNOTS

COVERAGES = (0.80, 0.90, 0.95)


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


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    train, validation, december = load_clean()
    daily = daily_market(train, validation)
    model = BlendModel().fit(train, daily)

    # ---- validation predictions -----------------------------------------------------------
    pred = pd.Series(model.predict(validation), index=validation["load_id"])
    template = load_template()
    template["predicted_rate"] = template["load_id"].map(pred).round(2)
    assert template["predicted_rate"].notna().all() and (template["predicted_rate"] > 0).all()
    template[["load_id", "predicted_rate"]].to_csv(ROOT / "validation_predictions.csv", index=False)

    widths = interval_widths()
    out = template.copy()
    for cov, w in widths.items():
        out[f"lower_{cov}"] = (out.predicted_rate * np.exp(-w)).round(2)
        out[f"upper_{cov}"] = (out.predicted_rate * np.exp(w)).round(2)
    out.to_csv(ARTIFACTS / "validation_predictions_with_intervals.csv", index=False)

    # ---- December chart inputs ------------------------------------------------------------
    dec_raw = load_december()
    dec_raw["predicted_rate"] = np.round(model.predict(december), 2)
    dec_raw["date"] = dec_raw["date"].dt.strftime("%Y-%m-%d")
    dec_raw.to_csv(DECEMBER_PATH, index=False)

    # ---- summary ---------------------------------------------------------------------------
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
        "december_pred_min_max": [float(dec_raw.predicted_rate.min()), float(dec_raw.predicted_rate.max())],
    }
    (ARTIFACTS / "model_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {ROOT / 'validation_predictions.csv'} and {DECEMBER_PATH}")


if __name__ == "__main__":
    main()
