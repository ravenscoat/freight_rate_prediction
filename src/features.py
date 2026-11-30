"""Feature engineering.

All target-derived features (lane / city encodings) are fit on the training rows only and applied to
later rows, so the date-based backtest never sees the future. Inside the training rows the encodings are
computed out-of-fold to stop the model from memorising its own labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

T0 = pd.Timestamp("2025-01-01")
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]


def _haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(h))


def base_features(df: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Features that need no target: geometry, load, calendar and market."""
    X = pd.DataFrame(index=df.index)
    X["distance"] = df["distance"]
    X["log_distance"] = np.log(df["distance"])
    X["weight"] = df["weight"]
    for i, eq in enumerate(EQUIPMENT):
        X[f"eq_{i}"] = (df["equipment"] == eq).astype(int)
    X["equipment_code"] = df["equipment"].map({e: i for i, e in enumerate(EQUIPMENT)})

    for c in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        X[c] = df[c]
    X["d_lat"] = df["delivery_lat"] - df["pickup_lat"]
    X["d_lon"] = df["delivery_lon"] - df["pickup_lon"]
    X["circuity"] = df["distance"] / _haversine(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon).clip(lower=1)

    X["market_index"] = df["market_index"]
    X["market_daily"] = df["date"].map(daily["market_index"])
    # quote_signal is deliberately NOT used. Within a day it carries no rate information (rel. rate-per-mile
    # is flat across its deciles); its daily level only rises near quarter-ends, which the explicit
    # quarter-end ramp already explains (daily R^2 0.987 with or without it). In backtests it caused
    # 2x higher error on the Aug-Sep fold because the trees used it as a quarter-end proxy.

    X["t"] = (df["date"] - T0).dt.days
    X["dow"] = df["date"].dt.day_of_week
    return X


def baseline_log_rpm(df: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """A rough, target-free reference level used to define residuals for the encodings."""
    return np.log(2.15) - 0.13 * (X["log_distance"] - np.log(950)) + 0.2 * (X["market_daily"] - 1)


class LaneEncoder:
    """Smoothed mean residual of log rate-per-mile for pickup, delivery and lane.

    Encodings shrink towards 0 (the baseline) with a prior of `k` pseudo-rows, so lanes with few
    loads and cities never seen in training get ~0 and the model falls back on coordinates.
    """

    KEYS = {"enc_pickup": ["pickup"], "enc_delivery": ["delivery"], "enc_lane": ["pickup", "delivery"],
            "enc_lane_eq": ["pickup", "delivery", "equipment"]}

    def __init__(self, k: float = 10.0, n_splits: int = 5, seed: int = 0):
        self.k, self.n_splits, self.seed = k, n_splits, seed
        self.tables: dict[str, pd.Series] = {}

    def _table(self, df, resid, keys):
        g = resid.groupby([df[k] for k in keys])
        return g.sum() / (g.count() + self.k)

    def _apply(self, df, tables):
        out = pd.DataFrame(index=df.index)
        for name, keys in self.KEYS.items():
            idx = pd.MultiIndex.from_frame(df[keys]) if len(keys) > 1 else df[keys[0]]
            out[name] = tables[name].reindex(idx).fillna(0.0).to_numpy()
        return out

    def fit_transform(self, df: pd.DataFrame, resid: pd.Series) -> pd.DataFrame:
        self.tables = {n: self._table(df, resid, k) for n, k in self.KEYS.items()}
        parts = []
        for fit_idx, enc_idx in KFold(self.n_splits, shuffle=True, random_state=self.seed).split(df):
            f = df.iloc[fit_idx]
            tables = {n: self._table(f, resid.iloc[fit_idx], k) for n, k in self.KEYS.items()}
            parts.append(self._apply(df.iloc[enc_idx], tables))
        return pd.concat(parts).loc[df.index]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._apply(df, self.tables)
