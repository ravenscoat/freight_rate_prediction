from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import score
from src.data import Cleaner, city_lookup, daily_market, flag_bad_labels
from src.features import LaneEncoder
from src.model import BlendModel, QuarterTime, ramp_basis

from .conftest import QUARTER_LEVEL, RAMP_COEF

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- cleaning
def test_cleaner_fixes_weights_and_fills_gaps(synthetic_train):
    raw = synthetic_train.copy()
    raw.loc[:9, "weight"] *= -1
    raw.loc[10:19, "weight"] = np.nan
    raw.loc[20:29, "market_index"] = np.nan
    cleaner = Cleaner(city_lookup(raw), daily_market(raw)).fit(raw)
    out = cleaner.transform(raw)
    assert (out.weight > 0).all()
    assert out[["weight", "market_index", "quote_signal"]].notna().all().all()
    assert np.allclose(out.weight[:10], -raw.weight[:10])


def test_cleaner_builds_december_style_rows(synthetic_train):
    """The December chart file has no coordinates or market columns."""
    cleaner = Cleaner(city_lookup(synthetic_train), daily_market(synthetic_train)).fit(synthetic_train)
    chart = synthetic_train[["pickup", "delivery", "distance", "equipment", "weight", "date"]].head(5)
    out = cleaner.transform(chart)
    for col in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index", "quote_signal"):
        assert out[col].notna().all(), col


def test_bad_labels_flagged_exactly(synthetic_train):
    df = synthetic_train.copy()
    corrupt = df.sample(200, random_state=0).index
    df.loc[corrupt[:100], "posted_rate"] *= 3.5
    df.loc[corrupt[100:], "posted_rate"] *= 0.3
    flagged = flag_bad_labels(df)
    assert set(df.index[flagged]) == set(corrupt)


# ---------------------------------------------------------------- time component
def test_ramp_is_zero_mid_quarter_and_full_at_quarter_end():
    b = ramp_basis(pd.Series(pd.to_datetime(["2025-11-01", "2025-11-15", "2025-12-31"])))
    assert np.allclose(b[0], 0) and np.allclose(b[1], 0)  # >45 days before Dec 31
    assert np.allclose(b[2], 1)


def test_quarter_time_recovers_ramp_and_persists_level():
    dates = pd.Series(pd.date_range("2025-01-01", "2025-10-31"))
    market = 1 + 0.1 * np.sin(np.arange(len(dates)))
    resid = 0.14 * market + dates.dt.quarter.map(QUARTER_LEVEL).to_numpy() + ramp_basis(dates) @ RAMP_COEF
    qt = QuarterTime().fit(dates, pd.Series(resid), pd.Series(market))
    assert np.allclose(qt.ramp_coef, RAMP_COEF, atol=1e-6)
    assert qt.market_coef == pytest.approx(0.14, abs=1e-6)
    # 2026Q1 was never seen: it must reuse the latest quarter (Q4) level, not fall back to zero or Q1.
    lv = qt.level(pd.Series(pd.to_datetime(["2025-10-15", "2026-02-01"])))
    assert lv[0] == pytest.approx(lv[1])


# ---------------------------------------------------------------- leakage
def test_lane_encoding_is_out_of_fold(synthetic_train):
    """A row's own target must not leak into its own training-time encoding."""
    df = synthetic_train.head(2000).reset_index(drop=True)
    resid = pd.Series(np.random.default_rng(0).normal(0, 0.05, len(df)))
    base = LaneEncoder(seed=0).fit_transform(df, resid)
    bumped = resid.copy()
    bumped.iloc[0] += 10.0
    moved = LaneEncoder(seed=0).fit_transform(df, bumped)
    assert np.allclose(base.iloc[0], moved.iloc[0])


def test_future_targets_cannot_change_predictions(synthetic_train, synthetic_future):
    daily = daily_market(synthetic_train, synthetic_future)
    train = synthetic_train.assign(bad_label=False)
    future = synthetic_future.drop(columns="posted_rate")
    p1 = BlendModel(seeds=(0,)).fit(train, daily).predict(future)
    shuffled = synthetic_future.assign(posted_rate=synthetic_future.posted_rate.sample(frac=1, random_state=1).to_numpy())
    daily2 = daily_market(synthetic_train, shuffled)
    p2 = BlendModel(seeds=(0,)).fit(train, daily2).predict(future)
    assert np.allclose(p1, p2)


# ---------------------------------------------------------------- model
def test_model_learns_synthetic_formula_including_quarter_end(synthetic_train, synthetic_future):
    daily = daily_market(synthetic_train, synthetic_future)
    model = BlendModel(seeds=(0,)).fit(synthetic_train.assign(bad_label=False), daily)
    pred = model.predict(synthetic_future)
    ape = np.abs(pred / synthetic_future.posted_rate - 1)
    assert (pred > 0).all()
    assert ape.mean() < 0.03
    late = synthetic_future.date >= "2025-12-20"
    assert abs(np.mean(np.log(pred[late] / synthetic_future.posted_rate[late]))) < 0.01  # ramp forecast unbiased


# ---------------------------------------------------------------- submission files (committed outputs)
def test_validation_predictions_pass_official_checks():
    score.validate_predictions(pd.read_csv(ROOT / "validation_predictions.csv"))


def test_december_predictions_pass_official_checks():
    dec = score.validate_december(pd.read_csv(ROOT / "data" / "december_chart_inputs.csv"))
    assert dec.predicted_rate.between(500, 1500).all()
