"""Synthetic data shaped like the assessment data, so tests run without Spotter's raw files."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model import ramp_basis  # noqa: E402

CITIES = {f"City{i}": (30 + i * 0.9, -120 + i * 2.7) for i in range(14)}
EQUIP_RPM = {"Dry Van": 2.05, "Reefer": 2.31, "Flatbed": 2.22}
QUARTER_LEVEL = {1: 0.0, 2: 0.02, 3: 0.034, 4: 0.06}
RAMP_COEF = np.array([0.03, 0.017, 0.008])


def make_loads(start="2025-01-01", end="2025-10-31", per_day=40, seed=0, with_target=True):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end)
    market = pd.Series(1 + 0.1 * np.sin(np.arange(len(dates)) * 2 * np.pi / 7), index=dates)
    rows = []
    names = list(CITIES)
    for d in dates:
        for _ in range(per_day):
            p, q = rng.choice(names, 2, replace=False)
            dist = float(rng.uniform(70, 3000))
            eq = rng.choice(list(EQUIP_RPM))
            mi = market[d] + rng.normal(0, 0.01)
            rows.append(dict(pickup=p, delivery=q, pickup_lat=CITIES[p][0], pickup_lon=CITIES[p][1],
                             delivery_lat=CITIES[q][0], delivery_lon=CITIES[q][1], distance=round(dist, 1),
                             equipment=eq, weight=float(rng.uniform(5000, 47500)), date=d,
                             market_index=mi, quote_signal=float(rng.normal(2.05, 0.25))))
    df = pd.DataFrame(rows)
    df.insert(0, "load_id", [f"TR-{i:06d}" for i in range(1, len(df) + 1)])
    if with_target:
        log_rpm = (np.log(df.equipment.map(EQUIP_RPM)) - 0.13 * np.log(df.distance / 950) + 0.14 * df.market_index
                   + df.date.dt.quarter.map(QUARTER_LEVEL) + ramp_basis(df.date) @ RAMP_COEF
                   - 0.004 * (df.pickup_lat - 35) + rng.normal(0, 0.012, len(df)))
        df["posted_rate"] = np.round(np.exp(log_rpm) * df.distance, 2)
    return df


@pytest.fixture(scope="session")
def synthetic_train():
    return make_loads()


@pytest.fixture(scope="session")
def synthetic_future():
    return make_loads("2025-11-01", "2025-12-31", per_day=20, seed=1)
