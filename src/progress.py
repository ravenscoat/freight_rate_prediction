"""Console progress output: numbered steps, indented details and timings."""
from __future__ import annotations

import time
from contextlib import contextmanager

import lightgbm as lgb


def step(i: int, n: int, title: str) -> None:
    print(f"\n[{i}/{n}] {title}", flush=True)


def info(text: str) -> None:
    print(f"      {text}", flush=True)


@contextmanager
def timed(label: str):
    """Print `label ... 1.2s` once the block finishes."""
    start = time.perf_counter()
    yield
    info(f"{label} ({time.perf_counter() - start:.1f}s)")


def lgbm_progress(n_trees: int, every: int = 300):
    """LightGBM callback: training error as trees are added (log scale, so RMSE ~= % error)."""

    def _callback(env: lgb.callback.CallbackEnv) -> None:
        it = env.iteration + 1
        if it % every == 0 or it == n_trees:
            mse = env.evaluation_result_list[0][2]
            info(f"  tree {it:>5,}/{n_trees:,}   training error {100 * mse ** 0.5:.2f}%")

    _callback.order = 10
    return _callback
