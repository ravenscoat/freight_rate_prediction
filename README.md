# 🚚 Freight Rate Prediction

[![tests](https://github.com/ravenscoat/freight_rate_prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/ravenscoat/freight_rate_prediction/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![LightGBM](https://img.shields.io/badge/model-LightGBM%20%2B%20Ridge-green)

Predicts truckload freight rates for **Nov–Dec 2025** from **Jan–Oct 2025** history
(Spotter Machine Learning Engineer assessment).

| | |
|---|---|
| **Accuracy** | **1.48% MAPE** in out-of-time backtests (baseline: 4.82%) |
| **New cities** | 1.59% MAPE on loads touching cities never seen in training |
| **Key finding** | Rates climb **~6% in the last 40 days of every quarter**, then reset |

📄 **[Read the full report (PDF)](report/Freight_Rate_Report.pdf)**

---

## 📦 Deliverables

| File | Description |
|---|---|
| [`validation_predictions.csv`](validation_predictions.csv) | `load_id,predicted_rate` for all 12,000 validation loads |
| [`report/Freight_Rate_Report.pdf`](report/Freight_Rate_Report.pdf) | Validation and split approach, results, December chart |
| [`scorer_results/candidate_december.png`](scorer_results/candidate_december.png) | December chart from the provided `score.py` |
| [`data/december_chart_inputs.csv`](data/december_chart_inputs.csv) | The 31 December rows with predictions filled in |
| [`artifacts/validation_predictions_with_intervals.csv`](artifacts/validation_predictions_with_intervals.csv) | *Extra:* predictions with 80 / 90 / 95% intervals |

---

## 📈 December prediction chart

Fixed lane: Lexington → Fort Wayne · 360 mi · Dry Van · 32,000 lb · only the date changes.

![December prediction chart](scorer_results/candidate_december.png)

The shape comes from two patterns found in the data:
- **Weekly market cycle:** the market index peaks every Thursday.
- **Quarter-end ramp:** December is a quarter-end, so rates rise through the second half of the month.

---

## 🔍 Key finding: rates rise before every quarter-end

After removing distance, location, equipment and weight, the day-to-day rate level is explained almost
entirely (**R² 0.987**) by three things: the market index, a level that steps up each quarter, and this ramp:

![Quarter-end ramp](artifacts/figures/quarter_end_ramp.png)

The ramp repeats almost identically in Q1, Q2 and Q3, and does not appear at normal month-ends.

---

## 🚀 Quick start

**1. Set up** (Python 3.12)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**2. Add the data.** Spotter's raw files are not committed. Put them in `data/`:

```
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
```

**3. Run**

```bash
python -m src.backtest   # compare models with date-based folds   (~5 min)
python -m src.train      # train on Jan–Oct, write the prediction files
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m src.report     # rebuild the PDF report
```

**Run the tests** (no data needed):

```bash
python -m pytest -q
```

All randomness is seeded, so every rerun produces identical files.

<details>
<summary><b>What <code>python -m src.train</code> prints</b> (about 10 seconds)</summary>
<br>

```
[1/6] Loading data
      train_test.csv                48,000 labelled loads   Jan 01 - Oct 31 2025
      validation.csv                12,000 loads to predict  Nov 01 - Dec 31 2025

[2/6] Cleaning
      corrupted rates removed      677 (1.41%) -> training on 47,323 loads
      cities only in validation   8: Allentown, Charlotte, Chicago, ...

[3/6] Training the model (Jan - Oct 2025)
      Daily component fitted on 304 days
        quarter-end ramp        +5.8% on the last day of a quarter
      LightGBM model 1/3 (seed 0)
        tree   300/1,500   training error 1.80%
        ...
        tree 1,500/1,500   training error 1.53%
      Ridge trained (0.3s)

[4/6] Predicting validation loads (Nov - Dec 2025)
[5/6] Predicting the fixed December chart
      Dec 1 $830  ->  Dec 31 $891
[6/6] Writing files

Expected accuracy (from the date-based backtest): 1.48% MAPE, median 1.24%
```

</details>

---

## 🧠 Approach

<details>
<summary><b>1. Data cleaning</b>: every rule checked against the data first</summary>
<br>

| Issue | Evidence | Fix |
|---|---|---|
| Negative weights (292) | Same pattern as positive weights once flipped | Take the absolute value |
| Missing weights (300) | Random, no effect on rate | Equipment median |
| Missing market index (374) | 98% explained by the date | Same-day median |
| Corrupted rates (677, 1.4%) | 2–6× or 0.2–0.5× normal, with nothing in between | Drop from training |
| 8 new cities in validation | Not in training data | Use coordinates, not city IDs |

`quote_signal` is not used: it carries no rate information within a day and made one backtest fold twice as bad.

</details>

<details>
<summary><b>2. Train / test split</b>: why it's date-based</summary>
<br>

- **No random split.** Loads on the same day share a market level, so a random split leaks the test days' market into training and overstates accuracy.
- **Folds match the real task.** The real task trains through October (month 1 of Q4) and predicts Nov–Dec, which includes the quarter-end. The two main folds do the same:
  - Train Jan–Apr → test May–Jun
  - Train Jan–Jul → test Aug–Sep
- **Stress test.** Train Jan–Aug → test Sep–Oct, which crosses into a quarter the model has never seen.

</details>

<details>
<summary><b>3. Model</b>: two parts</summary>
<br>

**Target:** log(rate per mile). Distance drives most of the price, so modelling per-mile lets the model focus on everything else.

1. **Daily market component.** Market index + quarter level + quarter-end ramp, fitted on daily averages. It has few parameters, so it extends into Nov–Dec predictably.
2. **Load-level component.** A 60/40 blend of LightGBM and a spline Ridge on distance, coordinates, equipment, weight and each load's market deviation from its day.

</details>

<details>
<summary><b>4. Results</b>: all variants compared</summary>
<br>

| Model | MAPE | Median APE | Bias |
|---|---:|---:|---:|
| Rate-per-mile lookup (baseline) | 4.82% | 4.42% | −2.59% |
| LightGBM, no time handling | 3.46% | 3.07% | −3.19% |
| LightGBM, date as a feature | 2.23% | 1.75% | −1.63% |
| LightGBM, linear trend | 1.77% | 1.45% | +0.02% |
| LightGBM + quarter component | 1.49% | 1.26% | −0.14% |
| **Final: blend + quarter component** | **1.48%** | **1.24%** | **−0.14%** |

The blend and LightGBM alone are tied; the blend is kept because it is more stable on unseen cities.

</details>

<details>
<summary><b>5. Biggest risk</b>: is the December spike real?</summary>
<br>

The ramp appeared before all three observed quarter-ends. But `quote_signal`, which rose before each of those,
stays flat in Nov–Dec. The bet is symmetric: being wrong either way costs about **±1.8 MAPE points**, so the
better-supported side (keep the ramp) was chosen. Report section 5 has the full evidence.

</details>

---

## 🗂️ Project structure

```
├── src/
│   ├── data.py        loading and cleaning
│   ├── features.py    feature engineering
│   ├── model.py       final model
│   ├── backtest.py    date-based validation
│   ├── train.py       training + submission files
│   └── report.py      figures and PDF report
├── tests/             tests (no raw data needed)
├── report/            PDF report
├── artifacts/         results, figures, intervals
├── docs/              original assessment brief
└── score.py           provided scorer (unchanged)
```
