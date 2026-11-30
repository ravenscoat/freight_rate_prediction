# Freight Rate Prediction

Predicts the posted rate of truckload freight loads for Nov–Dec 2025 from Jan–Oct 2025 history.
Assessment brief: [`docs/Freight_Rate_ML_Assessment.pdf`](docs/Freight_Rate_ML_Assessment.pdf) · original instructions: [`docs/ASSESSMENT_README.md`](docs/ASSESSMENT_README.md)

**Deliverables**

| File | What it is |
|---|---|
| [`validation_predictions.csv`](validation_predictions.csv) | `load_id,predicted_rate` for all 12,000 validation loads |
| [`data/december_chart_inputs.csv`](data/december_chart_inputs.csv) | The 31 fixed December rows with `predicted_rate` filled in |
| [`report/Freight_Rate_Report.pdf`](report/Freight_Rate_Report.pdf) | Validation / split approach, results, and the `score.py` December chart |
| [`scorer_results/candidate_december.png`](scorer_results/candidate_december.png) | December chart produced by the provided `score.py` |
| [`artifacts/validation_predictions_with_intervals.csv`](artifacts/validation_predictions_with_intervals.csv) | Extra: same predictions with calibrated 80/90/95% intervals |

## Results (date-based backtest)

| Model | MAPE | Median APE | Bias |
|---|---|---|---|
| Rate-per-mile lookup (equipment × distance band) | 4.82% | 4.42% | −2.59% |
| LightGBM, no time handling | 3.46% | 3.07% | −3.19% |
| **Final: daily market/quarter component + LightGBM/Ridge blend** | **1.48%** | **1.24%** | **−0.14%** |

Loads touching cities never seen in training: 1.59% MAPE (8 validation cities are new).

## Setup and run (Python 3.12)

The assessment's raw data is not committed. Put Spotter's files in `data/` with these names:
`train_test.csv`, `validation.csv`, `validation_predictions_template.csv`
(`data/december_chart_inputs.csv` is included, already filled with predictions).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m src.data       # cleaning summary (optional)
python -m src.backtest   # date-based backtest of all model variants  (~5 min)
python -m src.train      # fit on Jan-Oct, write validation_predictions.csv + December predictions
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m src.report     # build report/Freight_Rate_Report.pdf
```

`src.train` uses the backtest residuals for the prediction intervals, so run `src.backtest` first.
All randomness is seeded, so reruns reproduce the same files.

**Tests:** `python -m pytest -q` (runs on every push via GitHub Actions; needs no raw data). They check the cleaning
rules, that the quarter-end ramp is recovered from synthetic data, that no future or own-row targets leak into
training, and that the committed submission files pass `score.py`'s own validators.

## Approach in brief

**Data quality** (`src/data.py`): negative weights are sign errors → `abs()`; missing weight → equipment median;
missing `market_index` → that day's median (date explains 97.8% of it); 677 corrupted rates (2–6× or 0.2–0.5× normal,
with an empty gap in between) are dropped from training; December chart rows get coordinates and market values from
lookups because the file doesn't have them.

**Split and validation** (`src/backtest.py`): out-of-time only. The real task trains through the first month of a
quarter (October) and predicts the next two months, which include the quarter-end. The two main folds reproduce that
exactly (Jan–Apr → May–Jun, Jan–Jul → Aug–Sep); a stress fold (Jan–Aug → Sep–Oct) tests a quarter never seen.

**Key finding**: after removing lane and load effects, the daily rate level is explained (R² 0.987) by the market index,
a level that steps up each quarter, and a ramp of ~+5.8% over the last ~40 days of every quarter. December is a
quarter-end, so the December chart rises through the month on top of the weekly market cycle. Whether December really
spikes is the biggest open risk (`quote_signal` stays flat in Nov–Dec); report section 5 weighs the evidence and
the cost of being wrong (about ±1.8 MAPE points either way).

**Model** (`src/model.py`): log(rate per mile) = daily component (market + quarter level + quarter-end ramp, fitted
by least squares on daily averages) + cross-sectional blend of LightGBM (60%) and spline-Ridge (40%) on distance,
coordinates, equipment, weight and each load's market deviation from its day. `quote_signal` is not used: it only
proxies the quarter-end ramp and made a backtest fold twice as bad.

## Layout

```
src/data.py       loading + cleaning (Cleaner, bad-label flag)
src/features.py   target-free features (+ optional lane encoder, off in final model)
src/model.py      QuarterTime daily component, RateModel, BlendModel (final)
src/backtest.py   date-based folds, model comparison, unseen-city test
src/train.py      final fit + submission files + prediction intervals
src/report.py     figures + PDF report
score.py          provided scorer (unchanged)
tests/            pytest suite on synthetic data + checks of the submission files
```
