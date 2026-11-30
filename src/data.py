"""Load and clean the freight-rate datasets.

Cleaning decisions (see the exploration notes in the report):
- weight: negative values are sign errors (their rate-per-mile matches positive rows), so take abs().
  Missing weights are filled with the training median for the same equipment type.
- market_index: date explains ~98% of its variance (it is a daily market level with a weekly cycle),
  so missing values are filled with the median market_index of loads on the same date
  (computed from train + validation features, never from targets).
- December chart rows have no coordinates, market_index or quote_signal: coordinates come from the
  city lookup, market_index / quote_signal from the daily medians of validation loads on that date.
- posted_rate: about 1.4% of rows are 2-6x too high or 0.2-0.5x too low versus the median rate per mile
  for their equipment and distance band, with nothing in between. They are spread evenly over months,
  lanes and equipment, and the error factor varies (not a unit mix-up), so they are flagged and
  dropped from training rather than repaired.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TRAIN_PATH = DATA_DIR / "train_test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"

TARGET = "posted_rate"
DISTANCE_BINS = [0, 150, 250, 400, 600, 800, 1000, 1300, 1600, 2000, 2500, np.inf]
# Ratio of a load's rate-per-mile to its (equipment, distance band) median.
# Real rows sit in 0.7-1.25; corrupted rows are < 0.5 or > 2, with an empty gap in between.
BAD_LABEL_LOW, BAD_LABEL_HIGH = 0.6, 1.5


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def load_train() -> pd.DataFrame:
    return _read(TRAIN_PATH)


def load_validation() -> pd.DataFrame:
    return _read(VALIDATION_PATH)


def load_december() -> pd.DataFrame:
    return _read(DECEMBER_PATH)


def load_template() -> pd.DataFrame:
    return pd.read_csv(TEMPLATE_PATH)


def city_lookup(*frames: pd.DataFrame) -> pd.DataFrame:
    """city -> (lat, lon), taken from both pickup and delivery columns of the given frames."""
    parts = []
    for df in frames:
        for side in ("pickup", "delivery"):
            parts.append(df[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    cities = pd.concat(parts).drop_duplicates()
    if cities["city"].duplicated().any():
        raise ValueError("a city has more than one coordinate pair")
    return cities.set_index("city")


def daily_market(*frames: pd.DataFrame) -> pd.DataFrame:
    """Per-date median of the market features (no targets involved)."""
    feats = pd.concat([df[["date", "market_index", "quote_signal"]] for df in frames])
    return feats.groupby("date")[["market_index", "quote_signal"]].median()


@dataclass
class Cleaner:
    """Fit on training data, then apply the same cleaning to any frame."""

    cities: pd.DataFrame
    daily: pd.DataFrame
    weight_fill: dict = field(default_factory=dict)

    def fit(self, train: pd.DataFrame) -> "Cleaner":
        self.weight_fill = train["weight"].abs().groupby(train["equipment"]).median().to_dict()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        # Coordinates (missing entirely for the December chart rows).
        for side in ("pickup", "delivery"):
            for axis in ("lat", "lon"):
                col = f"{side}_{axis}"
                looked_up = out[side].map(self.cities[axis])
                out[col] = out[col].fillna(looked_up) if col in out else looked_up

        # Weight: fix sign, fill missing by equipment. (No missing-flag column: missing rows price
        # the same as the rest, and a flag would mark all December chart rows as unusual.)
        out["weight"] = out["weight"].abs().fillna(out["equipment"].map(self.weight_fill))

        # Market features: fill from the daily medians.
        for col in ("market_index", "quote_signal"):
            daily = out["date"].map(self.daily[col])
            out[col] = out[col].fillna(daily) if col in out else daily

        missing = out[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "weight", "market_index", "quote_signal"]].isna().sum()
        if missing.any():
            raise ValueError(f"cleaning left missing values: {missing[missing > 0].to_dict()}")
        return out


def flag_bad_labels(train: pd.DataFrame) -> pd.Series:
    """True for rows whose posted_rate is implausibly far from similar loads."""
    rpm = train[TARGET] / train["distance"]
    band = pd.cut(train["distance"], DISTANCE_BINS)
    ratio = rpm / rpm.groupby([train["equipment"], band], observed=True).transform("median")
    return (ratio < BAD_LABEL_LOW) | (ratio > BAD_LABEL_HIGH)


def load_clean():
    """Return (train, validation, december) cleaned, with train['bad_label'] flagged."""
    train, validation, december = load_train(), load_validation(), load_december()
    cleaner = Cleaner(cities=city_lookup(train, validation), daily=daily_market(train, validation)).fit(train)
    train_c = cleaner.transform(train)
    train_c["bad_label"] = flag_bad_labels(train)
    return train_c, cleaner.transform(validation), cleaner.transform(december)


if __name__ == "__main__":
    train, validation, december = load_clean()
    raw_train, raw_val = load_train(), load_validation()
    print(f"train {train.shape}, validation {validation.shape}, december {december.shape}")
    print(f"negative weights fixed: train {(raw_train.weight < 0).sum()}, validation {(raw_val.weight < 0).sum()}")
    print(f"weights filled: train {raw_train.weight.isna().sum()}, validation {raw_val.weight.isna().sum()}")
    print(f"market_index filled: train {raw_train.market_index.isna().sum()}, validation {raw_val.market_index.isna().sum()}")
    print(f"bad labels flagged: {train.bad_label.sum()} ({train.bad_label.mean():.2%})")
    print("\nDecember chart rows after cleaning:")
    print(december[["date", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index", "quote_signal"]].head().to_string(index=False))
