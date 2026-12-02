"""Date-based backtest that mimics the real task.

The real task trains on Jan-Oct and predicts the next two months (Nov-Dec). Each fold here does the
same thing one step earlier: train on every month before a cut-off, test on the following two months.
A random split would let the model see loads from the same days/weeks it is tested on, which
overstates accuracy because the market level is shared by all loads on a day.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT, TARGET, daily_market, load_clean
from .model import BlendModel, RateModel
from .progress import info, step

FINAL = "blend lgbm+ridge (final)"

# The real task trains through the FIRST month of a quarter (Oct) and predicts the remaining two months,
# which contain the quarter-end (Nov-Dec). The two "matched" folds reproduce that exact position in the
# quarter. Sep-Oct is kept as a stress test: it crosses into a quarter whose level was never observed.
FOLDS = [("2025-05-01", "2025-07-01"), ("2025-08-01", "2025-10-01"), ("2025-09-01", "2025-11-01")]
MATCHED = {"2025-05..2025-07", "2025-08..2025-10"}
ARTIFACTS = ROOT / "artifacts"


def metrics(y, p) -> dict:
    err = p - y
    return {"MAE": np.mean(np.abs(err)), "RMSE": np.sqrt(np.mean(err**2)),
            "MAPE%": 100 * np.mean(np.abs(err) / y), "MedAPE%": 100 * np.median(np.abs(err) / y),
            "Bias%": 100 * np.mean(err / y)}


def _fold_label(start, end):
    kind = "matched" if f"{start[:7]}..{end[:7]}" in MATCHED else "stress test"
    last_train = pd.Timestamp(start) - pd.Timedelta(days=1)
    last_test = pd.Timestamp(end) - pd.Timedelta(days=1)
    return f"train Jan - {last_train:%b} -> test {pd.Timestamp(start):%b} - {last_test:%b}  ({kind})"


def run(variants: dict[str, dict], folds=FOLDS) -> pd.DataFrame:
    print("Loading and cleaning data", flush=True)
    train, validation, _ = load_clean()
    daily = daily_market(train, validation)
    info(f"{len(train):,} labelled loads ({train.bad_label.sum()} corrupted rates excluded from training and scoring)")
    info(f"{len(variants)} model variants x {len(folds)} date-based folds")
    rows, residuals = [], []
    for k, (start, end) in enumerate(folds, 1):
        fit = train[train.date < start]
        test = train[(train.date >= start) & (train.date < end)]
        clean = test[~test.bad_label]
        step(k, len(folds), "Fold: " + _fold_label(start, end))
        info(f"training on {(~fit.bad_label).sum():,} loads, testing on {len(clean):,} loads (never seen in training)")
        info(f"{'variant':<30} {'MAPE':>7} {'MAE':>8} {'bias':>8} {'time':>6}")
        for name, cfg in variants.items():
            model = BlendModel() if cfg == "blend" else RateModel(**cfg)
            t0 = time.perf_counter()
            pred = pd.Series(model.fit(fit, daily).predict(test), index=test.index)
            secs = time.perf_counter() - t0
            if name == FINAL:
                residuals.append(pd.DataFrame({"test": f"{start[:7]}..{end[:7]}", "date": test.date, "distance": test.distance,
                                               "log_ratio": np.log(test[TARGET] / pred), "bad_label": test.bad_label}))
            m = metrics(clean[TARGET].to_numpy(), pred[clean.index].to_numpy())
            m["MAE_all_labels"] = np.mean(np.abs(pred - test[TARGET]))
            rows.append({"variant": name, "test": f"{start[:7]}..{end[:7]}", **m})
            mark = "  <- final" if name == FINAL else ""
            info(f"{name:<30} {m['MAPE%']:>6.2f}% {m['MAE']:>7.1f}$ {m['Bias%']:>+7.2f}% {secs:>5.1f}s{mark}")
    res = pd.DataFrame(rows)
    if residuals:
        pd.concat(residuals).to_csv(ARTIFACTS / "backtest_residuals_final.csv", index=False)
    return res


def unseen_city_test(n_cities: int = 8, draws: int = 3, seed: int = 0) -> pd.DataFrame:
    """Validation has 8 cities never seen in training. Simulate that: on each matched fold, remove
    8 random cities from the training rows and score test loads that touch them vs. the rest."""
    train, validation, _ = load_clean()
    daily = daily_market(train, validation)
    rng = np.random.default_rng(seed)
    cities = sorted(set(train.pickup))
    rows = []
    for start, end in FOLDS[:2]:
        fit = train[train.date < start]
        test = train[(train.date >= start) & (train.date < end) & ~train.bad_label]
        for d in range(draws):
            hold = set(rng.choice(cities, n_cities, replace=False))
            info(f"fold {start[:7]}, draw {d + 1}/{draws}: hiding {', '.join(sorted(hold))}")
            f2 = fit[~fit.pickup.isin(hold) & ~fit.delivery.isin(hold)]
            ape = np.abs(BlendModel().fit(f2, daily).predict(test) / test[TARGET].to_numpy() - 1) * 100
            touch = (test.pickup.isin(hold) | test.delivery.isin(hold)).to_numpy()
            rows.append({"fold": start[:7], "draw": d, "MAPE_unseen_city%": ape[touch].mean(),
                         "MAPE_seen%": ape[~touch].mean(), "n_unseen": int(touch.sum())})
    return pd.DataFrame(rows)


VARIANTS = {
    "baseline (equip x dist)": dict(kind="baseline"),
    "ridge + splines, quarter": dict(kind="ridge", trend="quarter", use_encodings=False),
    "lgbm, no time": dict(kind="lgbm", trend="none"),
    "lgbm, t as feature": dict(kind="lgbm", trend="feature"),
    "lgbm, linear trend": dict(kind="lgbm", trend="detrend"),
    "lgbm, quarter, market in GBM": dict(kind="lgbm", trend="quarter", daily_market_explicit=False, use_encodings=False),
    "lgbm, quarter + lane enc": dict(kind="lgbm", trend="quarter", use_encodings=True),
    "lgbm, quarter": dict(kind="lgbm", trend="quarter", use_encodings=False),
    FINAL: "blend",
}

if __name__ == "__main__":
    ARTIFACTS.mkdir(exist_ok=True)
    names = sys.argv[1:] or list(VARIANTS)
    res = run({n: VARIANTS[n] for n in names})
    res.to_csv(ARTIFACTS / "backtest_results.csv", index=False)
    cols = ["MAE", "RMSE", "MAPE%", "MedAPE%", "Bias%", "MAE_all_labels"]
    matched = res[res.test.isin(MATCHED)].groupby("variant", sort=False)[cols].mean().round(3)
    print("\n" + "=" * 100)
    print("RESULTS: matched folds (train through month 1 of a quarter, predict the next 2 months), clean labels")
    print("=" * 100)
    print(matched.to_string())
    print("\nStress fold Sep-Oct (new quarter never seen):")
    print(res[~res.test.isin(MATCHED)].set_index("variant")[cols].round(3).to_string())
    summary = {"matched": matched.reset_index().to_dict("records")}
    if not sys.argv[1:]:
        print("\nUnseen-city test: hide 8 random cities from training, then score loads that touch them")
        uc = unseen_city_test()
        uc.to_csv(ARTIFACTS / "unseen_city_test.csv", index=False)
        summary["unseen_city"] = uc[["MAPE_unseen_city%", "MAPE_seen%"]].mean().round(3).to_dict()
        info(f"final model: {summary['unseen_city']['MAPE_unseen_city%']:.2f}% MAPE on unseen cities vs "
             f"{summary['unseen_city']['MAPE_seen%']:.2f}% on seen cities")
    (ARTIFACTS / "backtest_summary.json").write_text(json.dumps(summary, indent=2))
