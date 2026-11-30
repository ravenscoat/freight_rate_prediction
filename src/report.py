"""Build the PDF report (report/Freight_Rate_Report.pdf) from the data, backtest and scorer outputs.

Run after:  python -m src.backtest  ->  python -m src.train  ->  python score.py ...
"""
from __future__ import annotations

import json

import matplotlib
import matplotlib.dates
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .backtest import ARTIFACTS, FINAL, FOLDS, MATCHED
from .data import DISTANCE_BINS, ROOT, TARGET, daily_market, load_clean, load_train, load_validation
from .model import BlendModel, days_to_quarter_end, ramp_basis

FIG = ARTIFACTS / "figures"
OUT = ROOT / "report" / "Freight_Rate_Report.pdf"
INK, ACCENT, MUTED, GRID = "#1F2A30", "#064A56", "#8A9AA0", "#E3E9EB"
Q_COLORS = {"2025Q1": "#3B7EA1", "2025Q2": "#D08C2E", "2025Q3": "#5A9E5A", "2025Q4": "#B5485A"}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK, labelsize=8)


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------- figures
def fig_label_gap(train):
    rpm = train[TARGET] / train.distance
    band = pd.cut(train.distance, DISTANCE_BINS)
    rel = rpm / rpm.groupby([train.equipment, band], observed=True).transform("median")
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    bins = np.logspace(np.log10(0.15), np.log10(7), 120)
    ax.hist(rel[~train.bad_label], bins=bins, color=ACCENT, label="kept (47,323)")
    ax.hist(rel[train.bad_label], bins=bins, color="#C0504D", label="flagged as bad label (677)")
    ax.set_xscale("log"); ax.set_yscale("log")
    for x in (0.6, 1.5):
        ax.axvline(x, color=INK, linestyle="--", linewidth=0.8)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([0.2, 0.3, 0.5, 0.6, 1, 1.5, 2, 3, 5]); ax.set_xticklabels(["0.2", "0.3", "0.5", "0.6", "1", "1.5", "2", "3", "5"])
    ax.set_xlabel("rate per mile ÷ median for same equipment & distance band (log scale)", fontsize=8)
    ax.set_ylabel("loads (log)", fontsize=8)
    ax.legend(frameon=False, fontsize=8); _style(ax)
    return _save(fig, "label_gap.png")


def fig_split():
    fig, ax = plt.subplots(figsize=(7.2, 2.2))
    rows = [("Fold A (matched)", "2025-01-01", FOLDS[0][0], FOLDS[0][0], FOLDS[0][1]),
            ("Fold B (matched)", "2025-01-01", FOLDS[1][0], FOLDS[1][0], FOLDS[1][1]),
            ("Stress fold", "2025-01-01", FOLDS[2][0], FOLDS[2][0], FOLDS[2][1]),
            ("Final model", "2025-01-01", "2025-11-01", "2025-11-01", "2026-01-01")]
    for i, (name, a, b, c, d) in enumerate(rows[::-1]):
        a, b, c, d = map(pd.Timestamp, (a, b, c, d))
        ax.barh(i, (b - a).days, left=a, color=ACCENT, height=0.55)
        ax.barh(i, (d - c).days, left=c, color="#D08C2E" if name != "Final model" else "#B5485A", height=0.55)
        ax.text(pd.Timestamp("2024-12-28"), i, name, ha="right", va="center", fontsize=8, color=INK)
    for q in ("2025-04-01", "2025-07-01", "2025-10-01"):
        ax.axvline(pd.Timestamp(q), color=MUTED, linestyle=":", linewidth=0.8)
    ax.set_yticks([]); ax.set_xlim(pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01"))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ACCENT, label="train"), Patch(color="#D08C2E", label="backtest test"),
                       Patch(color="#B5485A", label="validation.csv (Nov-Dec)")],
              frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    _style(ax); ax.grid(False)
    return _save(fig, "split.png")


def daily_components(train, validation, model):
    """Actual daily market-wide component (from loads) vs the model's fitted/forecast component."""
    clean = train[~train.bad_label]
    time_eff = model.lgbm._time(clean)
    cross = model.predict_log_rpm(clean) - time_eff
    actual = pd.Series(np.log(clean[TARGET] / clean.distance).to_numpy() - cross, index=clean.date.to_numpy()).groupby(level=0).mean()
    dates = pd.Series(pd.date_range("2025-01-01", "2025-12-31"))
    md = dates.map(model.lgbm.daily["market_index"])
    fitted = pd.Series(model.lgbm.qtime.effect(dates, md), index=dates.to_numpy())
    return actual, fitted


def fig_daily(actual, fitted):
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.plot(actual.index, 100 * (np.exp(actual - fitted.mean()) - 1), color=MUTED, linewidth=0.9, label="actual daily level (from loads)")
    tr_part = fitted[fitted.index < pd.Timestamp("2025-11-01")]
    fc_part = fitted[fitted.index >= pd.Timestamp("2025-11-01")]
    ax.plot(tr_part.index, 100 * (np.exp(tr_part - fitted.mean()) - 1), color=ACCENT, linewidth=1.6, label="model: market + quarter level + quarter-end ramp")
    ax.plot(fc_part.index, 100 * (np.exp(fc_part - fitted.mean()) - 1), color="#B5485A", linewidth=1.8, label="forecast for validation (Nov-Dec)")
    for q in ("2025-04-01", "2025-07-01", "2025-10-01"):
        ax.axvline(pd.Timestamp(q), color=MUTED, linestyle=":", linewidth=0.8)
    ax.set_ylabel("rate level vs average (%)", fontsize=8)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    ax.legend(frameon=False, fontsize=7.5, loc="upper left"); _style(ax)
    return _save(fig, "daily_level.png")


def fig_ramp(actual, model):
    qt = model.lgbm.qtime
    dates = pd.Series(actual.index)
    md = dates.map(model.lgbm.daily["market_index"]).to_numpy()
    excess = actual.to_numpy() - qt.market_coef * md - qt.level(dates)
    dtq = days_to_quarter_end(dates)
    q = dates.dt.to_period("Q").astype(str).to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    for name in ("2025Q1", "2025Q2", "2025Q3"):
        m = q == name
        ax.plot(dtq[m], 100 * excess[m], ".", markersize=3.5, color=Q_COLORS[name], label=f"{name} actual")
    grid = np.arange(0, 91)
    ramp = ramp_basis(pd.Series(pd.Timestamp("2025-12-31") - pd.to_timedelta(grid, unit="D"))) @ qt.ramp_coef
    ax.plot(grid, 100 * ramp, color=INK, linewidth=2, label="fitted ramp (used for Dec)")
    ax.invert_xaxis(); ax.set_xlabel("days until quarter end", fontsize=8); ax.set_ylabel("rate vs quarter base (%)", fontsize=8)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left"); _style(ax)
    return _save(fig, "quarter_end_ramp.png")


def fig_backtest(res):
    m = res[res.test.isin(MATCHED)].groupby("variant", sort=False)["MAPE%"].mean()
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    cols = ["#B5485A" if v == FINAL else ACCENT for v in m.index]
    ax.barh(m.index[::-1], m.values[::-1], color=cols[::-1])
    for i, v in enumerate(m.values[::-1]):
        ax.text(v + 0.05, i, f"{v:.2f}%", va="center", fontsize=7.5, color=INK)
    ax.set_xlabel("MAPE % on matched folds (lower is better)", fontsize=8); _style(ax); ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=7.5)
    return _save(fig, "backtest.png")


def fig_december(model, december, dec_pred):
    ramp = ramp_basis(december.date) @ model.lgbm.qtime.ramp_coef
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.plot(december.date, dec_pred, color=ACCENT, linewidth=2, marker="o", markersize=3, label="predicted rate")
    ax.plot(december.date, dec_pred * np.exp(-ramp), color=MUTED, linewidth=1.4, linestyle="--", label="same, without quarter-end ramp")
    ax.set_ylabel("$", fontsize=8); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d"))
    ax.set_xlabel("December 2025 (day)", fontsize=8)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left"); _style(ax)
    return _save(fig, "december_decomposition.png")


def ramp_evidence(actual, model, train, validation):
    """Last 30 days vs mid-quarter (46-75 days before end), per quarter: rate level and the
    feature-side signals that could hint at a quarter-end spike in Nov-Dec, where rates are unknown."""
    feats = pd.concat([train, validation])
    day = feats.groupby("date").agg(qs=("quote_signal", "mean"), qs_sd=("quote_signal", "std"), n=("load_id", "size"))
    dates = pd.Series(day.index)
    dtq = pd.Series(days_to_quarter_end(dates), index=day.index)
    q = pd.Series(dates.dt.to_period("Q").astype(str).to_numpy(), index=day.index)
    qt = model.lgbm.qtime
    md = dates.map(model.lgbm.daily["market_index"]).to_numpy()
    lvl = pd.Series(np.nan, index=day.index)
    lvl.loc[actual.index] = actual.to_numpy() - qt.market_coef * md[day.index.isin(actual.index)]
    rows = []
    # train.csv and validation.csv sample loads at different daily volumes (~158 vs ~197/day), so the
    # feature comparisons only use mid-quarter days from the same file as the late window.
    in_val = pd.Series(day.index >= validation.date.min(), index=day.index)
    for name in ("2025Q1", "2025Q2", "2025Q3", "2025Q4"):
        late, mid = (q == name) & (dtq <= 30), (q == name) & (dtq > 45) & (dtq <= 75)
        same = in_val == in_val[late].iloc[0]
        rate = 100 * (np.exp(lvl[late].mean() - lvl[mid].mean()) - 1) if lvl[late].notna().any() else np.nan
        rows.append([name, "not observed" if np.isnan(rate) else f"{rate:+.1f}%",
                     f"{100*(day.qs[late].mean()/day.qs[mid & same].mean()-1):+.1f}%",
                     f"{100*(day.qs_sd[late].mean()/day.qs_sd[mid & same].mean()-1):+.1f}%",
                     f"{100*(day.n[late].mean()/day.n[mid & same].mean()-1):+.1f}%"])
    return rows


def ramp_cost(model, validation):
    """Extra MAPE points if the truth has a fraction k of the ramp but we predict the full ramp."""
    r = ramp_basis(validation.date) @ model.lgbm.qtime.ramp_coef
    return {k: 100 * np.mean(np.abs(np.exp((1 - k) * r) - 1)) for k in (0.0, 0.5)}


def fig_december_sensitivity(model, december, dec_pred):
    ramp = ramp_basis(december.date) @ model.lgbm.qtime.ramp_coef
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for scale, style, label in [(1.0, "-", "full ramp (submitted)"), (0.5, "--", "half ramp"), (0.0, ":", "no ramp")]:
        ax.plot(december.date, dec_pred * np.exp((scale - 1) * ramp), style, color=ACCENT if scale == 1 else MUTED,
                linewidth=2 if scale == 1 else 1.4, label=label)
    ax.set_ylabel("$", fontsize=8); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d"))
    ax.set_xlabel("December 2025 (day)", fontsize=8)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left"); _style(ax)
    return _save(fig, "december_sensitivity.png")


# ---------------------------------------------------------------- PDF
def build():
    train, validation, december = load_clean()
    daily = daily_market(train, validation)
    raw_tr, raw_va = load_train(), load_validation()
    res = pd.read_csv(ARTIFACTS / "backtest_results.csv")
    resid = pd.read_csv(ARTIFACTS / "backtest_residuals_final.csv")
    uc = pd.read_csv(ARTIFACTS / "unseen_city_test.csv")
    summ = json.loads((ARTIFACTS / "model_summary.json").read_text())
    model = BlendModel().fit(train, daily)
    dec_pred = model.predict(december)
    actual, fitted = daily_components(train, validation, model)

    figs = {"gap": fig_label_gap(train), "split": fig_split(), "daily": fig_daily(actual, fitted),
            "ramp": fig_ramp(actual, model), "bt": fig_backtest(res), "dec": fig_december(model, december, dec_pred),
            "sens": fig_december_sensitivity(model, december, dec_pred)}
    evidence = ramp_evidence(actual, model, train, validation)
    cost = ramp_cost(model, validation)

    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=17, textColor=colors.HexColor(ACCENT), spaceAfter=4)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12.5, textColor=colors.HexColor(ACCENT), spaceBefore=10, spaceAfter=4)
    B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.2, leading=12.6, alignment=TA_LEFT, textColor=colors.HexColor(INK))
    S = ParagraphStyle("S", parent=B, fontSize=8, leading=10.5, textColor=colors.HexColor("#4A5A60"))
    bl = lambda items: [Paragraph(f"• {t}", B) for t in items]

    C = ParagraphStyle("C", parent=B, fontSize=7.8, leading=9.6)
    CH = ParagraphStyle("CH", parent=C, fontName="Helvetica-Bold")

    def table(data, widths, hi_row=None):
        data = [[Paragraph(str(c), CH if i == 0 or i == hi_row else C) for c in row] for i, row in enumerate(data)]
        t = Table(data, colWidths=widths, hAlign="LEFT")
        st = [("FONT", (0, 0), (-1, -1), "Helvetica", 8), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
              ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)), ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(ACCENT)),
              ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6F7")]),
              ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
        if hi_row is not None:
            st.append(("FONT", (0, hi_row), (-1, hi_row), "Helvetica-Bold", 8))
        t.setStyle(TableStyle(st))
        return t

    img = lambda p, w=17: Image(str(p), width=w * cm, height=w * cm * plt.imread(p).shape[0] / plt.imread(p).shape[1])

    matched = res[res.test.isin(MATCHED)].groupby("variant", sort=False)[["MAPE%", "MedAPE%", "MAE", "RMSE", "Bias%", "MAE_all_labels"]].mean()
    stress = res[~res.test.isin(MATCHED)].set_index("variant")["MAPE%"]
    fin = matched.loc[FINAL]; base = matched.loc["baseline (equip x dist)"]
    r = resid[resid.test.isin(MATCHED)]
    cov = {k: (np.abs(r.log_ratio[~r.bad_label]) <= w).mean() for k, w in summ["interval_half_width_log"].items()}
    cov_all = {k: (np.abs(r.log_ratio) <= w).mean() for k, w in summ["interval_half_width_log"].items()}
    ucm = uc[["MAPE_unseen_city%", "MAPE_seen%"]].mean()

    st = []
    st += [Paragraph("Freight Rate Prediction: Validation Approach & Results", H1),
           Paragraph("Machine Learning Engineer assessment · Spotter · data: 48,000 labelled loads (Jan–Oct 2025), 12,000 validation loads (Nov–Dec 2025)", S),
           Spacer(1, 6)]
    st += [Paragraph("Summary", H2)] + bl([
        f"<b>Model:</b> rate-per-mile model = explicit <b>daily market component</b> (market index + a level per quarter + a "
        f"<b>quarter-end ramp</b>) × a <b>cross-sectional model</b> (60/40 blend of LightGBM and spline-Ridge) for distance, geography, equipment and weight.",
        f"<b>Validation:</b> date-based backtests built to <b>match the real task's position in the quarter</b> (train through the first month of a quarter, "
        f"predict the next two months). Final blend: <b>{fin['MAPE%']:.2f}% MAPE</b> (median {fin['MedAPE%']:.2f}%, bias {fin['Bias%']:+.2f}%), "
        f"vs {base['MAPE%']:.2f}% for a rate-per-mile lookup baseline.",
        f"<b>Key finding:</b> in every quarter, rates climb roughly linearly over the last ~40 days to about "
        f"<b>+{summ['ramp_at_quarter_end_pct']:.1f}%</b> on quarter-end, then reset. December is a quarter-end, so the December chart rises "
        f"from ${dec_pred.min():.0f} to ${dec_pred.max():.0f}, with the weekly market cycle on top.",
        f"<b>Robustness:</b> loads touching cities never seen in training score {ucm['MAPE_unseen_city%']:.2f}% MAPE vs {ucm['MAPE_seen%']:.2f}% "
        f"(8 validation cities are new). Calibrated 80/90/95% prediction intervals are provided as an extra file.",
    ])

    st += [Paragraph("1. Data checks and cleaning", H2),
           Paragraph("All checks are in <font face='Courier'>src/data.py</font>. Each rule was tested against the data before it was applied:", B)]
    st.append(table([
        ["Issue", "Evidence", "Action", "Rows (train / val)"],
        ["Negative weights", "Same distribution & rate-per-mile as positive rows once flipped", "abs(weight)", f"{(raw_tr.weight<0).sum()} / {(raw_va.weight<0).sum()}"],
        ["Missing weight", "Random (~0.6% per equipment); no rate difference", "Fill with equipment median (train)", f"{raw_tr.weight.isna().sum()} / {raw_va.weight.isna().sum()}"],
        ["Missing market_index", "Date explains 97.8% of its variance", "Fill with that day's median", f"{raw_tr.market_index.isna().sum()} / {raw_va.market_index.isna().sum()}"],
        ["Corrupted posted_rate", "2–6x or 0.2–0.5x the norm, empty gap between (fig.)", "Drop from training", f"{summ['bad_labels_dropped']} (1.41%) / –"],
        ["New cities in validation", "8 cities (1,447 rows) never in train", "Coordinates instead of city IDs", "– / 1,447"],
        ["December rows lack market data", "No coords / market_index in chart file", "City lookup + daily medians", "31 rows"],
    ], [3.3 * cm, 6.4 * cm, 4.4 * cm, 3.0 * cm]))
    st += [Spacer(1, 4), img(figs["gap"], 15.5),
           Paragraph("Bad labels: relative rate-per-mile of every load. Kept loads sit within 0.8–1.25x; corrupted ones are far outside with nothing in between, "
                     "so the cut-offs (dashed) are not sensitive. They are spread evenly over months, lanes and equipment, and the error factor varies "
                     "(not a unit mix-up), so they cannot be repaired. <font face='Courier'>quote_signal</font> was dropped as a feature: within a day it carries no "
                     "rate information, and its daily level only proxies the quarter-end ramp (daily R² 0.987 with or without it), while it doubled error on one backtest fold.", S)]

    st += [PageBreak(), Paragraph("2. How the data was split and validated", H2),
           Paragraph("<b>Why not a random split.</b> validation.csv is the two months <i>after</i> the labelled data. Loads on the same day share a market "
                     "level, so a random split lets the model see the test days' market and overstates accuracy. Every evaluation here is <b>out-of-time</b>: "
                     "train only on days before a cut-off, test on the days after.", B), Spacer(1, 3),
           Paragraph("<b>Why these folds.</b> The real task trains through October (the <i>first</i> month of Q4) and predicts Nov–Dec, which contain the "
                     "quarter-end. The two <b>matched folds</b> recreate exactly that: train Jan–Apr → test May–Jun, and train Jan–Jul → test Aug–Sep. "
                     "A third <b>stress fold</b> (train Jan–Aug → test Sep–Oct) crosses into a quarter whose level was never seen, a harder case "
                     "than the real task. All target-derived steps (bad-label medians, encodings, interval widths) are fitted inside each training window.", B),
           Spacer(1, 4), img(figs["split"], 15.5), Spacer(1, 4)]
    rows = [["Variant", "MAPE %", "MedAPE %", "MAE $", "RMSE $", "Bias %", "MAE $ incl. bad labels", "Stress MAPE %"]]
    for v, x in matched.iterrows():
        rows.append([v, f"{x['MAPE%']:.2f}", f"{x['MedAPE%']:.2f}", f"{x.MAE:.1f}", f"{x.RMSE:.1f}", f"{x['Bias%']:+.2f}", f"{x.MAE_all_labels:.1f}", f"{stress[v]:.2f}"])
    st += [Paragraph("Backtest results (mean of matched folds; metrics on clean labels unless stated)", B), Spacer(1, 2),
           table(rows, [5.0 * cm, 1.4 * cm, 1.6 * cm, 1.4 * cm, 1.5 * cm, 1.4 * cm, 2.6 * cm, 2.1 * cm], hi_row=len(rows) - 1), Spacer(1, 4),
           img(figs["bt"], 14.5),
           Paragraph("What the comparison shows: (1) time handling matters most. A GBM with no time information is biased −3%; adding <i>t</i> as a feature "
                     "or a linear trend helps but cannot represent the quarter structure. (2) Giving the GBM the raw daily market level lets it use the "
                     "market as a date proxy; modelling the daily level explicitly and giving the GBM only each load's deviation from its day's market is "
                     "more stable. (3) Lane target-encodings add nothing once coordinates are used, and hurt on unseen cities, so they are off. "
                     f"(4) <b>The final blend and LightGBM alone are tied</b> ({fin['MAPE%']:.2f}% vs {matched.loc['lgbm, quarter', 'MAPE%']:.2f}%, "
                     "well inside fold-to-fold noise). The blend is kept for robustness, not accuracy: on loads touching unseen cities Ridge "
                     "is more accurate than LightGBM, and the blend was best or within 0.01 points of the best in every fold. "
                     "Nine variants were compared on the same two folds, so small differences between the top variants should not be over-read.", S)]

    st += [PageBreak(), Paragraph("3. The key pattern: quarter-level steps and a quarter-end ramp", H2),
           Paragraph("After removing distance, geography, equipment and weight, the remaining <b>daily</b> rate level is explained to R² 0.987 by three terms: "
                     f"the market index (coefficient {summ['market_coef_log']:.3f} on log rate), a level that steps up each quarter "
                     f"(Q1→Q4: {', '.join(f'{100*(np.exp(v-summ['quarter_levels_log']['2025Q1'])-1):+.1f}%' for v in summ['quarter_levels_log'].values())} vs Q1), "
                     "and a ramp before quarter-end that repeats almost identically in Q1, Q2 and Q3. Month-ends that are not quarter-ends show nothing. "
                     "This is consistent with the industry quarter-end effect (shippers pushing volume to hit quarterly targets) and the year-end peak.", B),
           Spacer(1, 4), img(figs["ramp"], 15.5), Spacer(1, 2), img(figs["daily"], 15.5),
           Paragraph("For Nov–Dec the Q4 level is already observed in October, so it is carried forward; only the ramp shape is reused from earlier quarters.", S)]

    st += [PageBreak(), Paragraph("4. Fixed December prediction chart (from the provided score.py)", H2),
           img(ROOT / "scorer_results" / "candidate_december.png", 17),
           Paragraph("Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb; only the date changes. Two real effects drive the shape: the <b>weekly market cycle</b> "
                     "(market_index peaks on Thursdays: Dec 4, 11, 18, 25; it is ~98% date-driven and is taken from the validation loads on each December day) and the "
                     "<b>quarter-end ramp</b> through the second half of the month. The dashed line below removes the ramp to show its size.", B),
           Spacer(1, 2), img(figs["dec"], 15.5),
           Paragraph(f"Sanity check: this lane's Dry Van loads in Aug–Oct priced at $790–$840 per 360 mi at lighter weights; Q4's higher level and the 32k lb "
                     f"weight put early December at ~${dec_pred[0]:.0f}.", S)]

    st += [PageBreak(), Paragraph("5. Is the December spike real? Evidence, decision, and cost if wrong", H2),
           Paragraph("Rates for Nov–Dec are unknown, but validation.csv has the loads' features. Comparing the last 30 days of each quarter "
                     "with mid-quarter (46–75 days before the end):", B), Spacer(1, 3),
           table([["Quarter", "Rate level", "quote_signal mean", "quote_signal spread", "Loads per day"]] + evidence,
                 [2.4 * cm, 2.8 * cm, 3.4 * cm, 3.6 * cm, 3.0 * cm]), Spacer(1, 4)] + bl([
        "<b>For the ramp:</b> rates rose before all three observed quarter-ends with the same shape, and a year-end freight peak is "
        "the common pattern in the industry.",
        "<b>Against it:</b> quote_signal's level and spread rose before each of the three earlier quarter-ends, but are flat through "
        "Nov–Dec (Nov–Dec quote_signal is flatter than any period of the training data). Load volume says nothing either way.",
        "<b>Reading:</b> either December has no spike, or quote_signal was produced differently for the validation months and is not "
        "informative there. The second fits the other evidence: quote_signal carries no rate information within a day, and using it "
        "made backtests worse.",
        f"<b>Decision:</b> the bet is symmetric. If the truth has no spike, the full ramp adds ~{cost[0.0]:.1f} MAPE points on the "
        f"validation set (half ramp: ~{cost[0.5]:.1f}); leaving the ramp out costs the same ~{cost[0.0]:.1f} points if the spike is real. "
        "For absolute-error metrics the best single choice is the more likely scenario, not the average, so the full ramp is submitted.",
    ]) + [Spacer(1, 3), img(figs["sens"], 15.5)]

    st += [Paragraph("6. Model", H2)] + bl([
        "<b>Target:</b> log(rate per mile). Distance is the dominant driver (r = 0.91 with rate); modelling per-mile lets the trees spend their splits "
        "on everything else, and the log makes effects multiplicative, as freight pricing is.",
        "<b>Daily component</b> (<font face='Courier'>QuarterTime</font>): least squares on daily mean residuals: market index + quarter dummies + "
        "piecewise-linear ramp with knots 45/30/15 days before quarter-end. Few parameters, so it extrapolates predictably.",
        "<b>Cross-sectional component:</b> LightGBM (3 seeds) and a spline-Ridge on distance, coordinates, lat/lon deltas, circuity, equipment, weight, "
        "day-of-week and each load's market deviation from its day's median; blended 60/40 in log space. Ridge extrapolates better to new cities, "
        "LightGBM captures interactions; accuracy is tied with LightGBM alone (see section 2).",
        f"<b>Prediction intervals:</b> split-conformal widths from the matched-fold residuals (true out-of-time forecasts). Empirical coverage on clean labels: "
        + ", ".join(f"{k}% → {100*v:.1f}%" for k, v in cov.items())
        + f"; including corrupted labels: " + ", ".join(f"{k}% → {100*v:.1f}%" for k, v in cov_all.items()) + ".",
    ])
    st += [Paragraph("7. Risks and limitations", H2)] + bl([
        f"<b>December spike</b> (section 5): the largest single risk, about ±{cost[0.0]:.1f} MAPE points on the validation set.",
        "<b>Corrupted labels in the hidden truth.</b> If ~1.4% of the validation labels carry the same corruption, no model can match them; they inflate "
        "RMSE far more than MAE/MAPE (see the 'incl. bad labels' column).",
        "<b>One year of history.</b> Quarter levels are carried forward, not forecast. The stress fold (new quarter never seen) shows the cost: ~2.1% MAPE.",
    ])
    st += [Paragraph("8. Reproduce", H2), Paragraph(
        "<font face='Courier' size='8'>python -m venv .venv · pip install -r requirements.txt · python -m src.backtest · python -m src.train · "
        "python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv · python -m src.report</font>", B)]

    OUT.parent.mkdir(exist_ok=True)
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                            title="Freight Rate Prediction: Validation Approach & Results")
    doc.build(st)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    build()
