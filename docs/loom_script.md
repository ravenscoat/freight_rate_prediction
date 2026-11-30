# Loom script (target 2:30, camera on)

Have open: `report/Freight_Rate_Report.pdf`, `src/model.py`, `src/backtest.py`. Times are cumulative.

---

**0:00 – Intro (10s)**
"Hi, I'm ___. This is my freight rate model. It predicts Nov–Dec rates at about 1.5% error in a backtest that
copies the real task's set-up. I'll cover what I found, how I cleaned the data, the model, how I validated it, and the code."

**0:10 – Key findings from exploring the data (35s)** · *report page 3*
- "Distance explains most of the rate, so I model rate *per mile* instead."
- "The big finding: once you remove lane and load effects, the daily rate level is explained almost entirely
  (R² 0.987) by three things: the market index, a level that steps up every quarter, and a **ramp in the last ~40 days of
  every quarter**, up to about +6%, which then resets. It repeats almost identically in Q1, Q2 and Q3 and doesn't happen at
  normal month-ends. December is a quarter-end, so it matters for the December chart."
- "The market index is about 98% set by the date, with a weekly cycle."
- "City price differences follow latitude, which is how the model handles the 8 cities only seen in validation."

**0:45 – Data-quality issues (25s)** · *report page 1, histogram*
- "Negative weights: same distribution as positive ones, so a sign error. I flipped them."
- "Missing weight and market index: filled from the equipment median and the daily median."
- "677 rates are corrupted, 2–6 times too high or too low. This chart shows there's nothing in between, so they're easy
  to separate. I drop them from training."
- "And I dropped `quote_signal`. It only stood in for the quarter-end ramp and made one backtest fold twice as bad."

**1:10 – Model choice (25s)** · *report section 5*
- "Two parts. A small daily model with market, quarter level and the ramp. It has few parameters, so it extends into
  Nov–Dec in a predictable way. Then a 60/40 blend of LightGBM and a spline Ridge for the differences between loads:
  distance, location, equipment, weight."
- "Separating them mattered. When LightGBM got the daily market level directly, it used it to tell dates apart and
  memorised noise. Giving it only each load's deviation from its day's market fixed that."

**1:35 – Training and validation / the split (30s)** · *report page 2, fold timeline*
- "No random split. The validation set is the two months after training, and loads on the same day share a market,
  so a random split would make the model look better than it is."
- "The real task trains through the first month of a quarter and predicts the rest, including the quarter-end.
  So my two main folds do the same thing: Jan–Apr to May–Jun, and Jan–Jul to Aug–Sep. A third fold tests a quarter the model hasn't seen."
- "Result: 1.48% MAPE against 4.8% for a lookup baseline, about 1.6% on unseen cities, and calibrated prediction intervals."

**2:05 – Code walkthrough (20s)** · *show files*
- `src/data.py`: "the Cleaner learns its fill values on training data, then applies them everywhere."
- `src/model.py`: "QuarterTime is the daily component, BlendModel is the final model."
- `src/backtest.py`: "the matched folds and every variant I compared." "The README runs everything end to end, and reruns give identical output."

**2:25 – Close (5s)**
"The main risk is how big December's spike will be. It's covered in the report. Thanks!"
