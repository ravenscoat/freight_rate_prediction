"""Rate model: predicts log(rate per mile), then multiplies back by distance.

Modelling rate-per-mile rather than raw rate takes the dominant distance effect out of the target,
so the trees spend their splits on market, geography, equipment and lane effects instead.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from .data import DISTANCE_BINS, TARGET
from .features import LaneEncoder, base_features, baseline_log_rpm
from .progress import info, lgbm_progress, timed

LGB_PARAMS = dict(objective="regression", learning_rate=0.03, n_estimators=1500, num_leaves=31,
                  min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  reg_lambda=1.0, verbose=-1, random_state=0)


RAMP_KNOTS = (45, 30, 15)  # days before quarter-end where the ramp may change slope


def days_to_quarter_end(dates: pd.Series) -> np.ndarray:
    return (dates.dt.to_period("Q").dt.end_time.dt.normalize() - dates).dt.days.to_numpy()


def ramp_basis(dates: pd.Series) -> np.ndarray:
    dtq = days_to_quarter_end(dates)
    return np.column_stack([np.clip(k - dtq, 0, None) / k for k in RAMP_KNOTS])


class QuarterTime:
    """Market-wide time effect on log rate-per-mile that market_index does not explain.

    Fitted on daily mean residuals:  resid_day = a * market_daily + level[quarter] + ramp(days to quarter end)
    The data shows (i) a level that steps up each quarter and (ii) a ~linear ramp over the last ~40 days of
    every quarter to about +5%, which resets on day 1 of the next quarter. Quarters not seen in training reuse
    the latest quarter's level (persistence).
    """

    def fit(self, dates: pd.Series, resid: pd.Series, market_daily: pd.Series) -> "QuarterTime":
        d = pd.DataFrame({"date": dates, "r": resid, "m": market_daily}).groupby("date").mean()
        dt = pd.Series(d.index)
        q = dt.dt.to_period("Q").astype(str).to_numpy()
        self.quarters = sorted(set(q))
        Q = np.column_stack([(q == k).astype(float) for k in self.quarters])
        A = np.column_stack([d["m"].to_numpy(), Q, ramp_basis(dt)])
        coef = np.linalg.lstsq(A, d["r"].to_numpy(), rcond=None)[0]
        self.market_coef = coef[0]
        self.levels = dict(zip(self.quarters, coef[1:1 + len(self.quarters)]))
        self.ramp_coef = coef[1 + len(self.quarters):]
        return self

    def level(self, dates: pd.Series) -> np.ndarray:
        q = dates.dt.to_period("Q").astype(str)
        last = self.levels[self.quarters[-1]]
        return q.map(self.levels).fillna(last).to_numpy(dtype=float)

    def effect(self, dates: pd.Series, market_daily: pd.Series | None = None) -> np.ndarray:
        """Daily market-wide effect: quarter level + quarter-end ramp (+ market term if given)."""
        out = self.level(dates) + ramp_basis(dates) @ self.ramp_coef
        if market_daily is not None:
            out = out + self.market_coef * market_daily.to_numpy()
        return out


@dataclass
class RateModel:
    kind: str = "lgbm"            # "baseline" | "ridge" | "lgbm"
    trend: str = "quarter"        # "none" | "feature" (t as a feature) | "detrend" (linear) | "quarter"
    # If True, the daily market level is modelled in the explicit daily component and the GBM only sees
    # each load's deviation from its day's market (market_index is ~98% date-driven, so a GBM given the raw
    # level can use it as a date proxy and memorise day-specific noise).
    daily_market_explicit: bool = True
    use_encodings: bool = True
    trend_window_days: int = 365  # how much recent history the linear trend is fitted on
    params: dict = field(default_factory=lambda: dict(LGB_PARAMS))
    seeds: tuple = (0,)
    verbose: bool = False         # print training progress (used by src.train)

    # ---- helpers -------------------------------------------------------------------------
    def _features(self, df, enc):
        X = base_features(df, self.daily)
        if self.use_encodings:
            X = pd.concat([X, enc], axis=1)
        if self.trend != "feature":
            X = X.drop(columns=["t"])
        if self._explicit():
            X["market_dev"] = X["market_index"] - X["market_daily"]
            X = X.drop(columns=["market_index", "market_daily"])
        return X

    def _explicit(self):
        return self.trend == "quarter" and self.daily_market_explicit

    def _time(self, df):
        if self.trend == "detrend":
            t = (df["date"] - pd.Timestamp("2025-01-01")).dt.days.to_numpy()
            return self.slope * (t - self.t_ref)
        if self.trend == "quarter":
            md = df["date"].map(self.daily["market_index"]) if self._explicit() else None
            return self.qtime.effect(df["date"], md)
        return np.zeros(len(df))

    # ---- API -----------------------------------------------------------------------------
    def fit(self, train: pd.DataFrame, daily: pd.DataFrame) -> "RateModel":
        self.daily = daily
        train = train[~train["bad_label"]] if "bad_label" in train else train
        y = np.log(train[TARGET] / train["distance"])

        if self.kind == "baseline":
            band = pd.cut(train["distance"], DISTANCE_BINS)
            self.table = y.groupby([train["equipment"], band], observed=True).median()
            return self

        X0 = base_features(train, daily)
        resid = y - baseline_log_rpm(train, X0)

        # Time effect that the market index does not explain.
        t = X0["t"]
        if self.trend == "detrend":
            recent = t >= t.max() - self.trend_window_days
            mk = np.c_[np.ones(recent.sum()), t[recent], X0.loc[recent, "market_daily"]]
            self.slope = np.linalg.lstsq(mk, resid[recent], rcond=None)[0][1]
            self.t_ref = t.max()
        elif self.trend == "quarter":
            # Fit on residuals *before* the rough market term, so market and time are estimated jointly.
            raw = resid + 0.2 * (X0["market_daily"] - 1)
            self.qtime = QuarterTime().fit(train["date"], raw, X0["market_daily"])
            if self.verbose and self.kind != "ridge":  # the blend's Ridge fits the identical component
                qt = self.qtime
                q1 = qt.levels[qt.quarters[0]]
                info(f"Daily component fitted on {train['date'].nunique()} days")
                info(f"  market index effect     {qt.market_coef:+.3f} on log rate")
                info("  quarter levels vs Q1    " + "  ".join(f"{k[-2:]} {100*(np.exp(v-q1)-1):+.1f}%" for k, v in qt.levels.items()))
                info(f"  quarter-end ramp        +{100*(np.exp(qt.ramp_coef.sum())-1):.1f}% on the last day of a quarter")
        time_eff = self._time(train)
        y_fit = y - time_eff

        self.encoder = LaneEncoder()
        enc = self.encoder.fit_transform(train, resid - time_eff) if self.use_encodings else None
        X = self._features(train, enc)
        self.columns = list(X.columns)

        if self.kind == "ridge":
            Xr = self._ridge_X(X)
            if self.verbose:
                info(f"Training spline Ridge on {len(Xr):,} loads x {Xr.shape[1]} features")
            with timed("Ridge trained") if self.verbose else nullcontext():
                self.models = [make_pipeline(SplineTransformer(n_knots=6, degree=3), StandardScaler(), Ridge(alpha=1.0))
                               .fit(Xr, y_fit)]
        else:
            if self.verbose:
                info(f"Training LightGBM on {len(X):,} loads x {X.shape[1]} features: {', '.join(X.columns)}")
            self.models = []
            for i, s in enumerate(self.seeds, 1):
                m = lgb.LGBMRegressor(**{**self.params, "random_state": s})
                if self.verbose:
                    info(f"LightGBM model {i}/{len(self.seeds)} (seed {s})")
                    with timed(f"  model {i} trained"):
                        # eval_set only reports training error; it does not change the fitted model.
                        m.fit(X, y_fit, eval_X=X, eval_y=y_fit, eval_metric="l2",
                              callbacks=[lgbm_progress(self.params["n_estimators"])])
                else:
                    m.fit(X, y_fit)
                self.models.append(m)
        return self

    def _ridge_X(self, X):
        return X.drop(columns=["equipment_code", "dow"], errors="ignore")

    def predict_log_rpm(self, df: pd.DataFrame) -> np.ndarray:
        if self.kind == "baseline":
            band = pd.cut(df["distance"], DISTANCE_BINS)
            idx = pd.MultiIndex.from_arrays([df["equipment"], band])
            return self.table.reindex(idx).to_numpy()
        enc = self.encoder.transform(df) if self.use_encodings else None
        X = self._features(df, enc)[self.columns]
        Xm = self._ridge_X(X) if self.kind == "ridge" else X
        pred = np.mean([m.predict(Xm) for m in self.models], axis=0)
        return pred + self._time(df)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log_rpm(df)) * df["distance"].to_numpy()


@dataclass
class BlendModel:
    """Final model: geometric blend of LightGBM (captures interactions) and spline Ridge (smooth, extrapolates
    better to unseen cities). Both share the explicit daily market / quarter-level / quarter-end-ramp component.
    Lane target encodings are off: they did not help on seen lanes and hurt on unseen cities."""

    w_lgbm: float = 0.6
    seeds: tuple = (0, 1, 2)
    verbose: bool = False

    def fit(self, train: pd.DataFrame, daily: pd.DataFrame) -> "BlendModel":
        self.lgbm = RateModel(kind="lgbm", use_encodings=False, seeds=self.seeds, verbose=self.verbose).fit(train, daily)
        self.ridge = RateModel(kind="ridge", use_encodings=False, verbose=self.verbose).fit(train, daily)
        return self

    def predict_log_rpm(self, df: pd.DataFrame) -> np.ndarray:
        return self.w_lgbm * self.lgbm.predict_log_rpm(df) + (1 - self.w_lgbm) * self.ridge.predict_log_rpm(df)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log_rpm(df)) * df["distance"].to_numpy()
