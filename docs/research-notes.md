# Research notes: repo turn monitor

Full record of the analysis behind the app, moved here from the front README on 16 December 2026. Individual project for Machine Learning with R (emlyon, 1BLAML).

The app forecasts where SOFR will print against the top of the Fed's target range on the coming month-ends and quarter-ends, up to 15 settlement days ahead, with ranges tested on past turns. Ordinary days are shown for context only: beyond a few days the model adds nothing to a simple autoregression. It grew out of the research question below, and this file records that analysis.

## Original research question

Which public factors explain the daily gap between SOFR and the Fed's administered rate (IORB), and does that explanation produce a signal that survives an honest backtest?

## Plan

1. Data: SOFR, EFFR with the target range, ON RRP and Standing Repo Facility operations from the New York Fed; the Treasury General Account from the Treasury's Daily Treasury Statement (Fiscal Data API); administered rates from Federal Reserve implementation notes. Public sources only, no key needed. FRED is optional and skipped when it is unreachable.
2. Explain: LASSO selects the drivers of the spread. Time-ordered splits, no look-ahead.
3. Use: a cash placement rule backtested with costs, then a desk view for a repo trader: the next day's call, the next turns and a term-versus-roll calculator. Results reported as they come, including weak ones.
4. Object: a Streamlit app on Streamlit Community Cloud, code in this repository.

## Run

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements-dev.txt   # requirements.txt alone runs only the app
    python src/fetch_data.py       # download SOFR, EFFR, ON RRP, TGA
    python src/build_dataset.py    # merge into data/processed/daily.csv
    python src/model_lasso.py      # walk-forward LASSO vs AR benchmarks
    python src/model_compare.py    # five stage-two models, including trees
    python src/dm_test.py          # Diebold-Mariano test against AR(1)
    python src/intervals.py        # 80% intervals from past errors only
    python src/turn_quantiles.py   # turn-day quantiles, scored against baselines
    python src/forward_backtest.py # the forward path, 1 to 20 days ahead
    python src/fetch_srf.py        # Standing Repo Facility take-up, rate check
    python src/backtest_carry.py   # the cash placement rule
    python src/turn_value.py       # what the 90% line is worth over a turn
    python src/confidence.py       # does disagreement between forecasts flag hard days?
    python src/importance.py       # permutation importance, read by the How it works page
    python -m unittest discover -s tests -v   # the test suite, also run by .github/workflows/tests.yml
    streamlit run app.py           # the app

The app refits nothing at start. It reads the frozen backtest tables in `data/processed` and, from the `data` branch (`src/live_feed.py`), the live log, the forward path and its archive, the rebuilt daily table and SRF take-up, with local fallbacks.

## Design and language

The active design is **tempered**: near-black dark mode, deep blue light mode, and Roboto for headings and body text. `src/design.py` holds it alongside three other validated designs (marine, institutional, editorial). To change design, edit `ACTIVE` there (or set `REPO_DESIGN`), then regenerate the Streamlit theme:

    python src/design.py tempered   # writes .streamlit/config.toml

The config declares both light and dark palettes and loads the fonts through `theme.font` and `theme.headingFont`, so the viewer switches night mode through Streamlit's own Settings menu and the charts follow.

The page switches between English and French from the control at the top right; English is the default and the choice is kept in `st.session_state["lang"]`. Every user-facing string lives in `src/i18n.py` as `STRINGS["en"]` and `STRINGS["fr"]`, with the same keys in both. To add or reword text, edit both entries there and refer to the key from `app.py` as `T["key"]`. Numbers go through `num()`, which gives `12,345.68` in English and `12 345,68` in French (narrow no-break space, decimal comma). Altair's axis tick labels stay in Vega's default English format, because `st.altair_chart` has no locale setting; axis titles, tooltips and labels inside the charts are translated.

    python -m unittest discover -s tests -v   # same keys in both languages; app runs in EN/FR, light/dark

## Live forecast

`src/forecast_next.py` downloads every required series again, rebuilds the daily table in a scratch directory (`.live_work/`, so the committed files are untouched), fits the same two-stage model on the latest 500 days and forecasts the deviation for the next settlement day (the backtest refits every 60 observations on the preceding 500; the live job refits on every run), with the 80% interval from the last 250 walk-forward errors. Each run appends one row to `data/live/forecast.csv`, and fills in the realised value of every earlier row whose target date has since been published. `tests/test_live.py` checks that the live feature row, model fit and SOFR mapping reproduce `model_lasso.py` and `build_dataset.py` exactly.

    REPO_SKIP_FRED=1 python src/forecast_next.py

`.github/workflows/daily.yml` is scheduled at 14:37 UTC on weekdays, with a backup at 15:47 UTC, off the busy start of the hour (it also runs by hand through workflow_dispatch). It commits the log, the 20-day forward path (`data/live/forward.csv`) and the forward-path archive (`data/live/forward_archive.csv`, below) to the `data` branch, so main's history carries no daily commits. The app reads these files from GitHub, hourly, and falls back to local copies.

GitHub starts scheduled runs late. From 9 November to 10 December 2026 every scheduled run began 1 to 22 hours after its slot, median 7.5 hours, and both slots slipped together. The daily forecast's inputs stop at the as-of date, and SOFR for the target day is only published at about 8:00 a.m. ET the next business day, so every scored forecast so far was issued before its print (24 of 24 on 16 December). That is not the same as useful to a desk: by 16 December none of the 24 first runs was ready by 10:00 a.m. ET on the settlement day, six first ran after the day had ended, and 2 December was never forecast. On 21 December the counts were 27 of 27 issued before the print, 0 of 27 ready by 10:00 a.m. ET and 7 first run after the day ended. Since the review of 21 December the Track record headline is the 10:00 a.m. count, the one that matters to a desk, with the other two in its caption (`desk.timing`). `desk.forecast_status` marks a next-print forecast as current before that cutoff, after the cutoff on its target day, and expired once the day is over, so a page need not headline a forecast whose day has passed. The log's `run_time_utc` is taken before the download and fit; from 17 December `finished_utc` records when the row was written.

### Forward-path archive

`forward.csv` is replaced on every run. `src/archive.py append` adds it to `forward_archive.csv`, one row per run and horizon, and stores with each month-end and quarter-end row the calibrated turn quantiles (q50, q90, q95) the app showed that day. `python src/archive.py backfill origin/data` rebuilt the archive from the history of the data branch, where every commit kept its `forward.csv`, `forecast.csv` and `daily.csv`: 39 runs from 10 November 2026, with quantiles from 13 November (the first commits had no `daily.csv`, so those runs keep their path without quantiles rather than borrow a later table). The quantile coefficients last changed on 10 November 2026, before the first of those runs, so the recomputed quantiles are the ones the app showed. The coefficient file changed again on 11 December 2026, so a backfill rerun after that date would have rebuilt different November quantiles. Since 21 December 2026 the archive is append-only: `merge` keeps the row already archived when a run is written twice, `backfill` only adds runs the archive lacks, and each new row stores the code commit (`model_sha`), a hash of the turn coefficient and median-policy files (`coefs_hash`), the archive time and `q_source` (live or backfill). The November rows predate these columns and carry them empty.

The app scores the archive against the prints: how one turn's forecast moved run after run, and the live record by horizon against the naive carry-forward. Until 21 December 2026 that record compared each forecast with the deviation from the 60-day median recomputed on the target day, while the forward backtest holds the median at the forecast origin. Those are different problems. The live score now uses the median stored with each forecast, as the backtest does, and adds the error in published SOFR against the implied SOFR the row showed. On the archive of 18 December, 80% range coverage by horizon moved from 80.0%, 72.2%, 72.2% and 85.8% to 80.0%, 72.2%, 67.8% and 78.8% (1, 2 to 5, 6 to 10, 11 to 20 days; at 11 to 20 days 89 of 113 instead of 97). Rows overlap across horizons, so they are not independent observations. Runs up to 22 December 2026 also carry a calendar error, described under Correction of 23 December 2026.

What exists when the job runs, on settlement day D at 9:37 a.m. ET (winter) or 10:37 a.m. ET (summer):

| series | source | published | latest at run time | used by the model as |
|---|---|---|---|---|
| SOFR, percentiles, volume | NY Fed | about 8:00 a.m. ET, next business day; revisable about 2:30 p.m. | D−1 | day t = D−1 |
| EFFR and target range | NY Fed | about 9:00 a.m. ET, next business day; revisable about 2:30 p.m. | D−1 | day t = D−1 |
| ON RRP take-up and award rate | NY Fed | same day, after the 1:15 p.m. ET close | D−1 | t−1 = D−2 |
| TGA closing balance | Daily Treasury Statement | 4:00 p.m. ET, next business day | D−2 | t−1 = D−2 |
| Calendar flags | rules | known in advance | D | target day D |
| Target range on D | implementation-note table | FOMC decision 2:00 p.m. ET, effective next day | needs a table row | `range_unconfirmed` = 1 if missing after an FOMC meeting |

So the forecast for D is available only on the morning of D: the model needs SOFR for D−1, which the NY Fed publishes at 8:00 a.m. on D. It is a same-day nowcast of the rate that D's trades will set, not a decision made the evening before.

The app has two pages in the top navigation (`st.navigation`), and each visit runs only its own page. Forecast has two tabs. Its Forecast tab leads with the next print and the next turn, beside one chart of our model, AR(1) and naive against the published SOFR, then the table of which model did best, the term-versus-roll calculator and the forward calendar. Its Performance tab scores every live forecast: prints inside the shown range with a 95% Wilson interval, mean error against naive, issue time against a 10:00 a.m. ET cutoff, filterable to the last 7 or 30 days, then how one turn's forecast moved and the record by horizon. How it works holds the method, the turn benchmark table, the limits and, folded, the full research. Dated entries below use the earlier page names: Track record is now the Performance tab, Research is now How it works. The implied level is exact, not approximate: `build_dataset.py` defines the deviation as SOFR minus the top of the target range minus the trailing 60-day median of that spread, all known the day before, so SOFR = top of range + (median + deviation) / 100, which `tests/test_live.py` checks on every day of the data. The panel warns when the forecast targets a day more than one business day back, and adds the RMSE against AR(1) once 20 target days have been scored.

The layout borrows from a classmate's public French power-price forecast (github.com/mollinjulien/prix-electricite-france): answer first, horizon cards, a separate performance tab, every issued forecast archived and scored in public, and a confidence level from model disagreement (tested here, not kept on the pages). Only the ideas were taken; that site's models are not public.

Business days follow the US government securities settlement calendar in `src/market_calendar.py`. It matches every SOFR publication date since April 2018. Against pandas' `USFederalHolidayCalendar` it adds Good Friday, keeps the Friday before a Saturday New Year's Day or Veterans Day open, starts Juneteenth in 2022, and adds the 5 December 2018 closure.

## Forward pressure calendar

The page opens on the next 20 settlement days. The daily job forecasts each day exactly as `src/forward_backtest.py` tests it: the AR(1) term iterated from today's deviation, plus the second-stage LASSO at that day's calendar flags, with the scarcity state (ON RRP, TGA, dispersion, volume) and the 60-day base held at today's values. Each day's 80% range comes from the last 250 walk-forward errors at the same horizon. Day 1 is the same-day call itself, which the job asserts.

The backtest runs this path from every out-of-sample date at 1, 2, 5, 10, 15 and 20 settlement days and scores it against AR(1) iterated to the same horizon, with at h = 1 an exact match to the walk-forward forecasts:

| h | days | n | RMSE model, bp | RMSE AR(1), bp | R² vs AR(1) | n interval | 80% coverage |
|---|---|---|---|---|---|---|---|
| 1 | other | 1528 | 1.78 | 1.80 | +0.019 | 1290 | 79.5% |
| 2 | other | 1526 | 2.56 | 2.58 | +0.021 | 1287 | 73.7% |
| 5 | other | 1523 | 3.14 | 3.15 | +0.007 | 1282 | 73.2% |
| 10 | other | 1519 | 3.49 | 3.48 | −0.002 | 1272 | 70.7% |
| 15 | other | 1514 | 3.69 | 3.69 | −0.001 | 1262 | 70.6% |
| 20 | other | 1509 | 3.84 | 3.83 | −0.004 | 1253 | 69.8% |
| 1 to 20 | turn | 76 to 77 | 4.13 to 6.05 | 4.42 to 6.22 | +0.05 to +0.13 | 63 to 65 | 56% to 63% |

The path's range holds 70% to 90% of outcomes on ordinary days up to 15 settlement days, but beyond a day or two the path adds almost nothing to AR(1): R² against it is +0.019 at 1 day, +0.007 at 5 and −0.002 at 10. On turn days the range holds only 56% to 63%. So the calendar plots everything against the top of the target range and shows turn days with the calibrated turn quantiles at the matching horizon (median, 90th and 95th percentile), while ordinary days are a muted context line labelled "context, AR decay", faded beyond five days. Full table in `data/processed/forward_backtest.csv`, one row per date and horizon in `forward_paths.csv`.

## Turn quantiles

The desk question is what the next month-end, quarter-end or year-end will cost. `src/turn_quantiles.py` forecasts SOFR minus the top of the target range on turn days at the 50th, 90th and 95th percentiles, with linear quantile regression (scikit-learn `QuantileRegressor`, solver `highs`, no penalty) on a quarter-end flag and past-only scarcity state: lagged ON RRP, TGA as published when the forecast is issued, and the trailing 60-day median spread. At some horizons the fit also takes the last print, chosen walk-forward (below). Each turn is forecast walk-forward from a fit on earlier turns only. Year-ends, 8 in the data, get no model.

Against the empirical quantiles of earlier turns of the same type, the model wins at every quantile for both turn types (paired pinball-loss tests, p ≤ 0.05; at most 0.001 except the month-end 95th percentile). Against the pooled 80% interval method mapped to the same quantiles it loses on the month-end median (p = 0.015) and is level otherwise. Fitting on the last 500 days only is worse everywhere. Scores in `data/processed/turn_quantile_scores.csv`.

The app forecasts turns weeks ahead, so the model is re-scored with the state taken 1, 5, 10 and 15 settlement days before each turn, then calibrated by split-conformal shifts: each quantile moves by the matching empirical quantile of earlier out-of-sample errors at the same horizon, using only turns already printed. On the 40 month-ends from October 2021:

| horizon | 90th pct coverage, raw | calibrated | 95th pct coverage, raw | calibrated |
|---|---|---|---|---|
| 1 day | 85% | 95% | 87.5% | 97.5% |
| 5 days | 82.5% | 95% | 90% | 97.5% |
| 10 days | 72.5% | 97.5% | 80% | 97.5% |
| 15 days | 70% | 90% | 75% | 97.5% |

Calibration removes the under-coverage of the upper quantiles, and overshoots a little; pinball loss improves at some horizons and worsens at others, because a wider upper quantile costs loss on calm turns. Quarter-ends (16) were already covered at the upper quantiles. The median stays biased low: even after calibration, month-ends printed above it 45% to 62.5% of the time, depending on horizon. A finite-sample (n + 1) version of the shift is scored too and is far more conservative. Full table, by type, horizon and version, in `data/processed/turn_quantile_horizons.csv`; coefficients and current shifts per horizon in `turn_quantile_coefs_horizon.csv`. **Median bias.** The same shift applies to the median. Share of turns printing at or below it, out of sample:

| type | horizon | n | raw | calibrated | used |
|---|---|---|---|---|---|
| month-end | 1 | 40 | 47.5% | 55.0% | raw |
| month-end | 5 | 40 | 40.0% | 45.0% | calibrated |
| month-end | 10 | 40 | 25.0% | 37.5% | calibrated |
| month-end | 15 | 40 | 35.0% | 37.5% | calibrated |
| quarter-end | 1 | 16 | 37.5% | 43.8% | calibrated |
| quarter-end | 5 | 16 | 50.0% | 56.2% | raw |
| quarter-end | 10 | 16 | 68.8% | 68.8% | raw |
| quarter-end | 15 | 16 | 43.8% | 43.8% | raw |

Where the shift does not bring the share closer to 50%, the raw median stays. The "used" column is the rule applied to every turn so far, which is what the app deploys (`data/processed/turn_median_bias.csv`); the app marks the raw median with a dagger and states its bias. Until 21 December 2026 the scored record used that same full-sample choice, picked by looking at the turns it was then scored on. Now each turn's median in the scores is chosen from earlier turns of its type and horizon only (`turn_quantiles.nested_median`, at least 8), so the record no longer contains that retrospective selection. The calibrated 90th and 95th percentiles were never affected.

**Inputs chosen walk-forward.** Two specifications compete at every horizon: the four inputs above, and the same plus the last print, SOFR minus the top of the range on the forecast date, because on the eve of a turn the pressure is already visible in it (second pass, below). Until 21 December 2026 the last print was used at one day only, a choice made after scoring both versions on the turns the app then reported. Now `turn_quantiles.select_nested` makes that choice inside the walk-forward: for each turn, the specification with the lower calibrated pinball loss (50th, 90th and 95th percentiles summed) on turns already printed by the forecast date is used, the four-input model until 12 such turns exist. The scores below are those nested forecasts, so selection is out of sample too. The app deploys the same rule run on every turn so far: the last print is in the fit at 1, 5 and 10 days, not at 15 (`spec` column of `turn_quantile_coefs_horizon.csv`). The nested record is somewhat worse than either fixed specification at some horizons (month-end 90th percentile at 5 days: 1.42 bp nested against 1.10 to 1.32 for the two fixed ones), the usual price of choosing honestly on a short history; `turn_ablation.csv` lists both.

The app uses the calibrated quantiles at the horizon closest to the settlement days left until each turn, in the Next turns panel and for turn days in the calculator, and shows that horizon's walk-forward coverage beside each forecast. A turn more than 15 settlement days away shows no line ("outside tested horizon"), and the calculator declines a window that holds one: reusing the 15-day fit there would look like a validated forecast. Live, the turn state takes ON RRP and TGA as of the forecast's as-of date (`roll_cost.cutoff_scarcity`), as the backtest does. Until 21 December 2026 the backtest used the TGA balance for the forecast date itself in 369 of its 371 horizon forecasts. The Daily Treasury Statement publishes that balance at 4:00 p.m. ET the next business day, after a morning forecast, so the backtest now takes the balance one day earlier (`turn_quantiles.as_published`), which is what the live app already used, and asserts that it is dated before the forecast origin.

## Naive benchmark

Every evaluation is also scored against two baselines that need no model: naive, the last value known when the forecast is made (yesterday's deviation carried forward, the `naive` column of `oos_predictions.csv`), and, for turn days, previous turn, the value printed on the last turn of any type.

**One day ahead** (`dm_test_naive.csv`; RMSE in bp; Diebold-Mariano with HAC variance and the Harvey-Leybourne-Newbold correction; negative statistic: the forecaster wins):

| group | n | model | naive | DM | p | AR(1) | DM vs naive | p |
|---|---|---|---|---|---|---|---|---|
| all | 1605 | 1.96 | 2.06 | −1.40 | 0.16 | 2.01 | −1.24 | 0.22 |
| 2024+ | 703 | 2.62 | 2.94 | −3.77 | 0.0002 | 2.80 | −2.68 | 0.008 |
| 2020 | 155 | 2.01 | 0.95 | +4.20 | <0.0001 | 1.19 | +2.36 | 0.020 |
| 2021 | 249 | 1.10 | 0.72 | +3.15 | 0.002 | 1.06 | +3.14 | 0.002 |
| 2022 | 249 | 0.85 | 0.86 | −0.89 | 0.37 | 0.85 | −0.89 | 0.37 |
| 2023 | 249 | 1.01 | 1.04 | −0.98 | 0.33 | 1.01 | −2.01 | 0.045 |
| 2024 | 250 | 2.29 | 2.55 | −2.50 | 0.013 | 2.38 | −2.28 | 0.023 |
| 2025 | 249 | 3.20 | 3.64 | −2.72 | 0.007 | 3.51 | −1.41 | 0.16 |
| 2026 | 204 | 2.16 | 2.35 | −1.32 | 0.19 | 2.25 | −0.84 | 0.40 |
| turn days | 77 | 4.13 | 4.11 | +0.03 | 0.98 | 4.42 | +1.39 | 0.17 |
| other days | 1528 | 1.78 | 1.89 | −1.79 | 0.07 | 1.80 | −1.69 | 0.09 |

On turn days the model also beats previous turn, 4.13 against 5.07 bp (p = 0.10).

**Forward path by horizon** (`forward_backtest_naive.csv`; RMSE in bp; naive holds today's deviation flat):

| h | other days: model / naive | R² vs naive | turn days: model / naive / previous turn | R² vs naive |
|---|---|---|---|---|
| 1 | 1.78 / 1.89 | +0.11 | 4.13 / 4.11 / 5.07 | −0.01 |
| 2 | 2.56 / 2.86 | +0.20 | 4.32 / 3.67 / 5.07 | −0.38 |
| 5 | 3.14 / 3.59 | +0.24 | 5.46 / 6.37 / 5.07 | +0.27 |
| 10 | 3.49 / 3.70 | +0.11 | 5.60 / 5.29 / 5.16 | −0.12 |
| 15 | 3.69 / 4.13 | +0.20 | 5.88 / 6.11 / 5.16 | +0.08 |
| 20 | 3.84 / 3.64 | −0.11 | 6.05 / 4.95 / 5.82 | −0.50 |

**Turn medians** (`turn_naive_median.csv`; mean absolute error in bp; naive is SOFR minus the top of the range on the forecast date; "model" is the median the app uses):

| type | h | n | model | naive | previous turn |
|---|---|---|---|---|---|
| month-end | 1 | 40 | 2.27 | 2.30 | 3.82 |
| month-end | 5 | 40 | 3.46 | 3.93 | 3.82 |
| month-end | 10 | 40 | 2.87 | 3.18 | 3.82 |
| month-end | 15 | 40 | 3.72 | 3.95 | 3.82 |
| quarter-end | 1 | 16 | 2.56 | 4.00 | 4.44 |
| quarter-end | 5 | 16 | 3.52 | 5.69 | 4.44 |
| quarter-end | 10 | 16 | 3.66 | 4.75 | 4.44 |
| quarter-end | 15 | 16 | 4.06 | 4.81 | 4.44 |

**Turn ranges** (`turn_naive_ranges.csv`): the naive range is naive plus the 5th to 95th percentiles of past naive errors at the same horizon, from turns already printed. Pinball loss in bp and the share of turns at or below the 90th percentile (target 90%):

| type | h | pinball p90: calibrated / naive | at or below p90: calibrated / naive | naive two-sided 80% coverage |
|---|---|---|---|---|
| month-end | 1 | 0.87 / 0.81 | 95% / 78% | 72% |
| month-end | 5 | 1.42 / 1.31 | 95% / 75% | 70% |
| month-end | 10 | 1.08 / 1.05 | 98% / 80% | 78% |
| month-end | 15 | 1.34 / 1.50 | 90% / 65% | 62% |
| quarter-end | 1 | 0.96 / 1.59 | 100% / 50% | 38% |
| quarter-end | 5 | 1.47 / 2.25 | 100% / 50% | 44% |
| quarter-end | 10 | 1.18 / 2.27 | 94% / 56% | 50% |
| quarter-end | 15 | 1.30 / 2.02 | 94% / 62% | 56% |

Where the model loses to naive, plainly: one day ahead in 2020 and 2021, significantly (RMSE 2.01 against 0.95 bp in 2020, 1.10 against 0.72 in 2021), so its full-period gain over naive is not significant (p = 0.16) and it only wins clearly from 2024; on turn days one day ahead it ties naive; the forward path loses to naive on turn days at 2 and 10 days and everywhere at 20 days; and the turn median only just beats naive on month-ends one day ahead, 2.27 against 2.30 bp. The naive range has lower pinball loss on month-ends at 1, 5 and 10 days, though it covers only 75% to 80% at its 90th percentile where the calibrated range covers 95% to 98%. None of the eight paired 95% bootstrap intervals against the naive range excludes zero (`turn_paired_q90.csv`), so the model has not been shown to beat it. On quarter-ends the calibrated quantiles beat naive at every horizon on both the median and the range. In the app, every comparison table in the Model section starts with the naive row, and a caption under Next turns says whether the calibrated range beats the naive one at the first turn's horizon.

## Analog table

`src/analogs.py` finds the 8 past turns of the same type whose scarcity state (lagged ON RRP, lagged TGA, trailing median spread) is closest to today's, by Euclidean distance after standardising each variable on data before the query date only. For each it shows what SOFR minus the top of the range printed and the 99th percentile of that day's SOFR trades. Year-ends are included and labelled history only. In the app an analog picker under the Next turns table shows each upcoming turn's table.

## Client note

Under the Next turns table, two lines for a client, filled from a fixed template in English or French with the panel's own numbers, for example: "Month-end is in 14 settlement days (Mon 30 Nov 2026). Against the top of the target range the model expects about −6.7 bp, with 90% of outcomes at or below +5.8 bp. Past month-ends in similar conditions printed between −12 and +22 bp." The analog range comes from the 8 closest past turns. A year-end gets a history-only variant. The note sits in a code box with a copy button; nothing is generated freely (`desk.client_note`).

## Term-versus-roll calculator

`src/roll_cost.py` prices rolling overnight across a window against a term repo quote. Each settlement day from `src/market_calendar.py` accrues to the next one, so a Friday carries the weekend, act/360 on both legs. Ordinary days within the next 20 take the tested forward path; later ones follow the AR(1) decay toward the trailing median. Month- and quarter-ends use the turn quantiles, with the median rule above. The app shows the expected roll, a stress case and the gap to the quote in bp, with a verdict from fixed templates. The stress case puts every day at its own 90th percentile at once, as if every day were bad together, so it is an upper reference rather than the 90th percentile of the average.

A window touching an FOMC decision or its effective day is not priced, because the cost depends on a policy path; meeting dates come from `data/fomc_meetings.csv`, sourced to the Fed's calendar. A window containing a year-end shows every past year-end print with its min, median and max, labelled history, not a forecast, prices the rest of the window, and reports the year-end print at which the quote would break even. `tests/test_roll.py` covers the day count, the averaging, turn days and these cases.

## Standing Repo Facility data

`data/srf_rates.csv` lists the Standing Repo Facility rate from every FOMC implementation note since the facility opened (44 to 10 December 2026) on 28 July 2021, each with its URL: a minimum bid rate through October 2025 and a fixed full-allotment rate from December 2025, always equal to the top of the target range. `src/fetch_srf.py` checks that equality on every effective date and writes daily take-up from the New York Fed markets API (`/api/rp/results/search.json`, repo operations from 29 July 2021) to `data/processed/srf_takeup.csv`. The API's range query carries no rate, which is why the notes are the source. The corridor chart draws the rate as a dashed line with a take-up panel below.

## Data

SOFR, EFFR with the Fed target range, and ON RRP come from the NY Fed API. The Treasury General Account (TGA) closing balance comes from the Treasury Fiscal Data API (Daily Treasury Statement), which changed its row labels twice, in October 2021 and April 2022. FRED timed out from the author's network and is optional.

`build_dataset.py` writes `data/processed/daily.csv`, one row per SOFR date from 2018-04-02 to 2026-10-26. Balance-sheet variables are lagged by one observation so that no feature uses information from the day it explains. The script asserts this.

## What the data decided

Three findings shaped the design, each from the data rather than from a prior.

A stress classifier is not viable. SOFR printed above the top of the target range on 62 of 2,140 days, above +10 bp on 16, above +25 bp on 7. There are too few positive cases to fit or validate a classifier.

One day dominates a least-squares fit. 17 September 2019 is 46% of the total squared deviation of the raw spread; the top five days are 53%. The modelling target is therefore the deviation from a trailing 60-day median, winsorised at a fixed ±25 bp (9 rows capped). The cap is stated, not fitted from sample percentiles, so it leaks nothing into the backtest.

The level drifts by regime, and the drift is the economics, not the signal. Yearly means of the raw spread run from -4.5 bp to -21.6 bp as ON RRP fell from about $2.0tn in 2022 to about $2bn in 2026. Subtracting the trailing median collapses yearly means to between -1.1 and +2.2 bp and drops 20-day autocorrelation from 0.39 to 0.10. The slow component is the regime to condition on; the fast component is what the model explains.

## What is being decided

A cash investor chooses each day between lending overnight in repo at SOFR and placing at the Fed's ON RRP facility at the award rate. The carry is the difference.

The carry is now known for all 2,140 days, and its shape across the reserve cycle is the economic spine of the project. Median carry by year: +20 bp in 2018, +15 bp in 2019, +9 bp in 2020, 0 bp in 2021, −1 bp in 2022 with 58.6% of days negative, +1 bp in 2023, +2 bp in 2024, +10 bp in 2025, +14 bp in 2026. High when reserves were scarce, zero or negative when the system was awash, high again as the facility drained.

The extremes are in there too. On 17 September 2019 SOFR printed 5.25% against an ON RRP offering rate of 2.00%, so lending overnight in repo paid 325 bp over the facility. That is what the corridor failing looks like.

That tracks a policy change exactly. From 17 June 2021 the Fed set the ON RRP rate 5 bp above the bottom of the target range, making the facility deliberately attractive, and usage rose to about $2.0tn. Effective 19 December 2024 it was realigned to the bottom of the range, the repo carry turned positive again, and usage fell to about $2bn. The spread against IORB moves the same way, from -11.5 bp in 2022 to -1.4 bp in 2026.

So the model predicts the carry, and the rule allocates between overnight repo and the facility. The benchmark is passive always-lend, which is a hard bar outside 2022.

## Result so far

The target is tomorrow's deviation of the spread from its own trailing 60-day median, winsorised at a fixed ±25 bp. Calendar flags are taken at t+1, because the calendar is known in advance. Everything measured from the market or the Fed's balance sheet is taken at t or earlier.

Zero is a weak benchmark and is not quoted alone. The trailing median removes the level of the spread but not a slow trend in it, so the deviation stays strongly autocorrelated, at 0.81 in the test window. An autoregression alone reaches an out-of-sample R² of 0.64 against zero. The only question worth asking is whether anything adds to it.

Two specification choices decide the answer, and both are reported rather than tuned away.

A single penalty across all coefficients loses to AR(1), at R² −0.07 against it, because the shared penalty shrinks the dominant autoregressive term in order to control the weak ones. Fitting the autoregression first and letting the LASSO explain its residual turns that into +0.04.

An expanding training window also loses, at −0.11 against AR(1), because the calendar effects are regime-dependent. The month-end premium is +9.6 bp in 2018 and +13.3 bp in 2019, essentially zero from 2020 to 2022 (+0.05, +0.07, +0.01), then +2.0, +3.5, +8.7 and +3.6 bp from 2023 to 2026. A model that weights every regime equally fits none of them. With a rolling 500-day window the two-stage model beats AR(1) by +0.04 overall and +0.13 from 2024 onwards, and by year it is +0.07 in 2024, +0.17 in 2025 and +0.08 in 2026.

**Is the gain significant? From 2024, yes. Over the full sample, no.** A Diebold-Mariano test on squared errors (`src/dm_test.py`: Newey-West HAC variance with automatic lag, Harvey-Leybourne-Newbold correction, Student t critical values) gives −3.71 from 2024 onwards, p = 0.0002. 2024 and 2025 are significant on their own (p = 0.008 and 0.005); 2026 to date is not (p = 0.22). Over the whole out-of-sample period from May 2020 the +0.04 is **not** significant (p = 0.26), because the model is significantly worse than AR(1) in 2020 (p = 0.0005). In 2022 the second stage selected nothing, so the forecasts equal AR(1) and the test is undefined. The full table is in `data/processed/dm_test.csv`.

**Prediction intervals.** `src/intervals.py` gives every out-of-sample forecast an 80% interval from the 10th and 90th percentiles of the previous 250 forecast errors, using only errors whose target date came before the forecast; a test that perturbs every later outcome checks there is no look-ahead. From May 2021 the interval covers 78.5% of outcomes overall and 79.5% outside month-ends, but only 58.5% on month-ends (65 days) and 36% on quarter-ends (22 days). Pooled errors understate month-end risk. Table in `data/processed/interval_coverage.csv`; bounds are the `lo80` and `hi80` columns of `oos_predictions.csv`.

The economics behind that is the point of the project. Calendar pressure only bites when reserves are scarce. In 2020 to 2022, with ON RRP usage around $2.0tn, month-end balance-sheet constraints had nothing to push against and the premium disappeared. As reserves drained it returned. The model selects month-end, mid-month settlement, quarter-end and month-start on the residual; the balance-sheet levels are selected rarely and with small coefficients.

## Testing the interaction claim: four rival specifications

The finding above is that calendar pressure only moves the spread when reserves are scarce. That is an interaction, and a linear model on calendar dummies cannot represent it: it learns one average month-end coefficient and applies it in every regime. So the claim is testable. Give a model the interaction explicitly, or give it a model class that finds interactions on its own, and it should do better.

`src/model_compare.py` runs five stage-two specifications through the identical two-stage structure, rolling 500-day window and AR(1) benchmark, so only the model differs. The interaction block is the calendar dummies multiplied by two past-only scarcity measures: the spread's own trailing median, and log ON RRP usage. Tree hyperparameters are fixed and conservative rather than tuned, because 500 rows of a noisy target is where tuning invents performance; the linear models get a cross-validated penalty, which if anything favours them.

| stage-two model | R² vs AR(1), all | 2024+ | RMSE |
|---|---|---|---|
| linear, main effects | **+0.044** | **+0.129** | **1.961** |
| linear + interactions | +0.006 | +0.085 | 1.999 |
| ridge + interactions | −0.319 | −0.020 | 2.303 |
| random forest | −0.093 | −0.070 | 2.096 |
| gradient boosting | −0.415 | −0.134 | 2.385 |

The hypothesis fails. Nothing beats plain main effects, and the more capacity a specification has, the worse it does.

The reading is that the rolling window is already doing the work. It only ever sees one regime at a time and relearns the local month-end coefficient at every refit, so an explicit interaction adds parameters without adding information. On a target this noisy that costs more than it returns. The regime-dependence is real, and it is handled by letting the model forget rather than by modelling it.

One result runs the other way and is worth keeping. In 2020, the regime break itself, the random forest scores −0.087 against the linear model's −1.832, a factor of twenty. A tree does not extrapolate outside the range it was trained on, so it degrades gently when the world moves; a linear model fitted to the old regime extrapolates confidently and is badly wrong. That is an argument for trees in a break and against them the rest of the time.

As a check, this script reproduces `model_lasso.py`'s headline numbers by an independent code path.

## Does the skill make money? No, and that is the finding

The rule places tomorrow's overnight cash either in repo at SOFR or at the ON RRP facility at the award rate, decided the day before, on all 1,605 out-of-sample days from 20 May 2020. The award rate is known on every one of them, rebuilt from the administered-rate table.

The carry decomposes exactly, and the script asserts it: carry = base + deviation + corridor, where base is the spread's trailing median and corridor is the gap between the top of the target range and the award rate. Base and corridor are both known the day before. So most of tomorrow's carry needs no model at all, and a rule given only the known part is the benchmark that matters. Judging against passive always-lend alone would credit the model for the corridor.

Over the 1,605 decision days the model covers, in basis points of annualised yield on overnight cash:

| rule | net bp | vs always-lend | vs known-only |
|---|---|---|---|
| always lend | 5.034 | — | −0.167 |
| known only, no model | 5.201 | +0.167 | — |
| AR(1) | 5.270 | +0.237 | +0.070 |
| two-stage LASSO | 5.273 | +0.239 | +0.072 |
| perfect foresight | 5.286 | +0.252 | +0.085 |

The whole opportunity, with tomorrow's carry known in advance, is 0.252 bp. A rule with no model captures two-thirds of it. The LASSO's margin over AR(1) is 0.003 bp, which is nothing.

This is the result after extending the administered-rate history back to 2018, which added 269 decision days. It did not move the conclusion, which is the point of having run it.

So the model has statistical skill, at R² +0.13 against AR(1) from 2024 (Diebold-Mariano p = 0.0002, though not significant over the full sample from 2020), and that skill is worth essentially nothing here. The reason is structural: the Fed's two facilities bound the corridor so tightly that the overnight placement decision has almost no money in it. The action is confined to 2022 and 2023. In 2022 always-lend gave up 1.55 bp against the facility and every smarter rule merely gets back to zero, which is why about $2.0tn sat at ON RRP: not to chase carry, but because the facility simply paid more. From 2024 the carry is positive every day and all rules collapse onto always-lend. In 2023 the carry is so thin that switching costs take the entire benefit, and even perfect foresight nets less than always-lend.

The honest conclusion is that the overnight placement decision is not a trading strategy. Where the model does earn its keep is in pricing the turns, which is what the app now leads with.

## Economic value

The two results connect. The point forecast earns nothing on the overnight choice: the LASSO adds 0.003 bp over AR(1), out of a whole prize of 0.252 bp a year (previous section). So this is a risk monitor, not a source of alpha. Its value is a range to budget against, and `src/turn_value.py` prices that range.

Read the 90% line as a break-even: the highest fixed rate a borrower who must fund over a turn should accept. For every out-of-sample turn (16 quarter-ends and 40 month-ends from 2020), every horizon (1, 5, 10 and 15 settlement days ahead) and two lines, the calibrated model's `q90_cal` and the naive range, the script takes the line as a SOFR level and the SOFR printed on the turn, and reports:

- **cushion**, max(line − realised, 0): what a borrower who locks at the line overpays;
- **overshoot**, max(realised − line, 0): what a borrower who rolls loses when the line fails;
- both in bp and in USD per $1bn, bp / 10,000 × 1bn × nights / 360, where a Friday turn carries three nights.

Nothing is refitted: the forecasts are the walk-forward ones in `turn_quantiles_horizon.csv`, and the hit counts are asserted against `turn_naive_ranges.csv`.

Quarter-ends:

| h | line | held | mean cushion bp | mean overshoot bp | worst overshoot bp | mean cushion $/bn | mean overshoot $/bn |
|---|---|---|---|---|---|---|---|
| 1 | model | 16/16 | 9.6 | 0.00 | 0.0 | 4,613 | 0 |
| 1 | naive | 8/16 | 1.1 | 1.64 | 10.0 (30 Sep 2024) | 531 | 606 |
| 5 | model | 16/16 | 14.7 | 0.00 | 0.0 | 7,251 | 0 |
| 5 | naive | 8/16 | 1.8 | 2.31 | 9.3 (30 Jun 2025) | 825 | 804 |
| 10 | model | 15/16 | 10.9 | 0.10 | 1.6 (30 Jun 2025) | 4,846 | 28 |
| 10 | naive | 9/16 | 1.7 | 2.33 | 12.0 (30 Jun 2025) | 750 | 880 |
| 15 | model | 15/16 | 12.7 | 0.04 | 0.6 (30 Sep 2025) | 6,027 | 11 |
| 15 | naive | 10/16 | 2.0 | 2.02 | 10.4 (30 Jun 2025) | 1,035 | 840 |

Month-ends:

| h | line | held | mean cushion bp | mean overshoot bp | worst overshoot bp | mean cushion $/bn | mean overshoot $/bn |
|---|---|---|---|---|---|---|---|
| 1 | model | 38/40 | 7.3 | 0.15 | 5.5 (31 Oct 2025) | 4,633 | 119 |
| 1 | naive | 31/40 | 1.7 | 0.70 | 12.7 (31 Oct 2025) | 1,147 | 383 |
| 5 | model | 38/40 | 8.9 | 0.59 | 21.8 (31 Oct 2025) | 5,026 | 466 |
| 5 | naive | 30/40 | 2.3 | 1.21 | 14.0 (31 Oct 2025) | 1,442 | 782 |
| 10 | model | 39/40 | 6.8 | 0.44 | 17.6 (31 Oct 2025) | 3,927 | 367 |
| 10 | naive | 32/40 | 1.5 | 1.00 | 22.7 (31 Oct 2025) | 921 | 756 |
| 15 | model | 36/40 | 6.9 | 0.72 | 23.7 (31 Oct 2025) | 4,269 | 591 |
| 15 | naive | 26/40 | 1.6 | 1.49 | 26.6 (31 Oct 2025) | 1,075 | 1,088 |

On quarter-ends the model's line failed in 2 of 64 forecasts, by 1.6 and 0.6 bp; the naive line failed 29 times, by up to 12.0 bp. The 64 forecasts are 16 quarter-ends, each forecast at four horizons, so they are not 64 independent tests. The price of that safety is the cushion, 12.0 bp on average against 1.6 bp: the model's line is a conservative budget, not a tight quote. On month-ends both lines miss 31 October 2025, a Friday turn. At h = 1 SOFR printed 5.5 bp above the model's line and 12.7 bp above the naive one; before the one-day fit took the last print (December 2026, below), the model's miss was 18.3 bp.

This is not a P&L. Public data has no term repo quotes, so there is no rate at which the turn could actually have been locked. SOFR is a benchmark, a volume-weighted median, not a dealable rate: a desk's own level differs by collateral and counterparty.

## Can the model tell an easy day from a hard one?

`src/confidence.py`. Three one-day forecasts exist before every target day: the naive carry-forward, AR(1) and the two-stage LASSO. Their standard deviation (the spread) is known in advance. Each out-of-sample day from May 2021 is put in a tertile of the spreads of the 250 days before it. Rolling cut points, not expanding ones: spreads have been larger since 2024, and expanding cut points put almost every recent day in the low level.

| level | days | mean absolute error, bp | inside the 80% interval |
|---|---|---|---|
| high | 505 | 0.58 | 90% |
| medium | 313 | 1.11 | 81% |
| low | 537 | 1.67 | 67% |

Since 2024 the gradient holds on all days (1.20, 1.47 and 2.14 bp; 86%, 78% and 62%). Spearman correlation of spread and absolute error: 0.67 over all days, 0.48 since 2024, both p < 0.001. The five stage-two models of the rival comparison disagree less usefully (0.36).

The catch is the turns. Since 2024 all 33 out-of-sample turn days fall in the low level, so on turns the label says nothing the calendar flag does not already say. Turns are what this app is for, so the label is not shown on the Forecast or Track record pages and the live job does not log it. It stays here as a documented result: the spread separates easy ordinary days from hard ones, and it cannot rank turns against each other.

A level-specific interval (past errors of the same level only) was also tested. It was narrower, 2.43 against 3.79 bp, but covered 68% of outcomes against 77% for the current interval, and its interval score was no better (7.50 against 7.33). So the interval stays as it is.

## Second pass (11 December 2026)

Every idea below was backtested walk-forward on the live daily table (2,170 days to 9 December 2026) before anything changed in the app. Scripts and outputs stay out of the main pipeline unless adopted.

**Adopted: the last print in the one-day turn fit.** The turn model was given three candidate inputs known on the forecast date: SOFR minus the top of the range that day (`last_spread`), the 99th percentile of SOFR trades that day, and calendar flags for foreign banks' reporting dates. Paired pinball-loss tests against the current four-input model, calibrated, on the same turns (negative: the new input helps):

| h | month-end q50 | q90 | q95 | quarter-end q50 | q90 | q95 |
|---|---|---|---|---|---|---|
| 1 | −0.48 (p 0.035) | −0.18 (0.51) | −0.29 (0.004) | −0.25 (0.34) | −0.42 (<0.001) | +0.19 (0.15) |
| 5 | −0.15 (0.37) | −0.10 (0.74) | −0.13 (0.24) | +0.10 (0.75) | +0.14 (0.35) | +0.32 (0.07) |
| 10 | −0.21 (0.14) | −0.38 (0.005) | −0.17 (0.40) | +0.21 (0.45) | −0.52 (0.010) | −0.51 (<0.001) |
| 15 | −0.19 (0.23) | +0.13 (0.33) | +0.08 (0.67) | −0.17 (0.56) | −0.20 (0.37) | +0.19 (0.21) |

At one day it helps clearly; at 5 and 15 days it does not, and 10 days alone is not a pattern, so at first only the one-day fit used it. Since 21 December 2026 that choice is made walk-forward at every horizon (Turn quantiles, above), and the scores above came from looking at all turns, so they overstate the gain. One-day median error on month-ends falls from 3.02 to 2.21 bp and now beats naive (2.30). The one-day 90% line on 31 October 2025 rises from +3.7 to +16.5 bp against a print of +22. The app's "what moves the line" caption shows each input's contribution against an average past turn.

**Not adopted: foreign banks' reporting dates.** Canadian banks close their fiscal year on 31 October and their quarters on the last day of January, April and July. Since 2023 the October month-end ranked first of the eight non-quarter month-ends in 2023, 2024 and 2025 and second in 2026. As inputs they did not help: an October flag in the turn model left month-end pinball loss flat on average (q90 1.30 against 1.27 bp) and cut 15-day coverage to 83%; a flag for all four Canadian quarter-ends was worse at the median and the 90th percentile and level at the 95th. In the one-day LASSO, R² against AR(1) moved from +0.048 to +0.047 (October) and +0.047 (all four). With one October turn a year, a flag has five or six observations to learn from; the October pattern is real in the data but too thin to fit.

**Not adopted, reported: training window.** The one-day model was refitted with rolling windows of 125, 200, 250, 300, 375, 500, 750 and 1,000 days and an expanding window, scored on the same 1,635 days from May 2020:

| window | RMSE, bp | vs 500: DM p, all days | 2024+ | turn days, RMSE |
|---|---|---|---|---|
| 250 | 1.87 | 0.001 | 0.74 | 3.24 |
| 375 | 1.90 | 0.001 | 0.20 | 3.58 |
| 500 | 1.96 | — | — | 4.10 |
| 750 | 2.01 | | | 4.52 |
| expanding | 2.12 | | | 5.38 |

Shorter windows win over the full sample, but the gain comes from 2020 and 2021, when the 500-day window still held the scarce-reserve regime of 2019 (2020: 1.38 against 2.01 bp). From 2024 there is no significant difference (p = 0.74 at 250, 0.20 at 375). 125 and 200 days do worse than 500 from 2024 (p = 0.06 for both). A rule that picks, each day, the window with the lowest error over the previous 250 days (past errors only) chose 250 or 375 on 93% of days and 500 on 7%, and beat the fixed 500 overall (p = 0.001) but not from 2024 (p = 0.36). So 500 is not the best window, but nothing beats it in the current regime; changing it would move every number in this README for a gain the current regime does not show. The finding is that a shorter memory recovers faster after a regime break.

**Not adopted: more calendar flags in the one-day LASSO.** Last three settlement days before a month-end (R² against AR(1) +0.048 to +0.062), business days 2 to 7 of the month (+0.052), days 18 to 24 (GSE cash window, +0.046), tax-date mid-month settlements (+0.050), all together +0.067. The pre-month-end flag is the only one picked in most refits (54%), and no gain is tested significant here; it is listed as a candidate, not adopted.

**Year-end history, re-based.** The year-end still has no model (8 observations). The hero card and the forward calendar now show past year-ends as a premium over their own trailing 60-day median, laid on today's median, instead of raw prints that mix the abundant-reserve years (2020 to 2022 all printed at −18 to −20 bp) with the scarce ones. Premiums: −2 to +55 bp over eight years, +6, +16 and +17 for the last three.

**Built 16 December 2026.**

The pre-month-end flag (last three settlement days before a month-end) was tested for significance in the one-day LASSO, on 1,638 days to 14 December 2026. Diebold-Mariano against the current model: all days p = 0.049, from 2024 p = 0.048, on the flagged days alone p = 0.11, turn days no gain. It was one of five flags tried, and with a Bonferroni correction for five tests the full-sample p is 0.25, so it is not adopted: the evidence is a borderline single test picked after a search.

The daily job now refreshes Standing Repo Facility take-up (`fetch_srf.py --takeup-only`, written to `data/live/srf_takeup.csv` on the data branch). A failed fetch keeps the last file and does not block the forecast. Before this the app's take-up tile showed the one-off snapshot of 6 November 2026.

The live record shows its bias, printed minus forecast, beside the mean error on Track record.

Research gains "When is the model wrong?": one-day backtest errors by kind of target day (`desk.error_by_day_type`). From 2024 the model's mean absolute error on month-end turns is 3.59 bp against 4.79 for AR(1) and 4.53 for naive, with a bias of +2.15 bp (prints above the forecast). On the 1 to 3 days before a turn it does no better than naive (1.76 against 1.77 bp). Over the full sample from May 2020 it loses to naive on turns (2.80 against 2.50 bp), the 2020 to 2021 weakness reported above.

## Peer review (16 December 2026)

An independent review with OpenAI Codex checked the repository, the live log and the reported numbers. Each critical and high finding was checked against the code and the data before anything changed. All of the ones below were confirmed; none was disproved.

**Two live scorecards.** The Forecast page shows a SOFR level and range in percent, but the Track record scored the model's own target, the capped gap to the 60-day median, with the realised Fed range. On 10 December 2026 the forecast assumed a 4.00% top (the 9 December hike was not yet in the rate table, and the row was flagged unconfirmed), showed 3.88% to 3.93%, and SOFR printed 4.15%; the deviation score still counted a hit. Track record now leads with the published-SOFR score: 19 of 24 prints inside the shown range (20 of 24 on the deviation), mean error of the shown level 2.44 bp against 2.54 bp for the last published SOFR (1.46 against 1.58 bp on the deviation). `tests/test_live.py` pins the 10 December case. The log adds `hit_level`, `naive_bp`, `naive_sofr_pct` and `finished_utc`; forecast columns are never rewritten.

**Timing.** The +6.2 bp line quoted for 30 November was issued at 23:57 ET on 30 November, after the settlement day. The last forecast for that turn made before it was +6.5 bp (run of 27 November, 18:46 ET); the print was +3.0 bp. See Live forecast above for the counts against a 10:00 a.m. ET cutoff.

**A calendar-only benchmark for turns.** The naive range pools month-end and quarter-end errors. A rule that knows the calendar, today's 60-day median plus the 90th percentile of the premium (spread minus its own 60-day median) on earlier turns of the same type, matches the model's quarter-end coverage (16, 16, 16 and 15 of 16 at 1, 5, 10 and 15 days). On p90 pinball loss the model is lower at every horizon (`turn_naive_ranges.csv`, method `historical premium`):

| p90 pinball, bp | 1 day | 5 | 10 | 15 |
|---|---|---|---|---|
| month-end: model / naive range / premium | 0.92 / 0.81 / 1.70 | 1.29 / 1.31 / 1.72 | 1.36 / 1.05 / 1.77 | 1.36 / 1.50 / 1.82 |
| quarter-end: model / naive range / premium | 0.76 / 1.59 / 1.51 | 1.30 / 2.25 / 1.51 | 1.43 / 2.27 / 1.52 | 1.32 / 2.02 / 1.53 |

Paired per-turn differences with a bootstrap over turns (`turn_paired_q90.csv`): against the premium the 95% interval excludes zero on month-ends at every horizon and on quarter-ends at one day (−0.75 bp, −1.22 to −0.29), not at 5 to 15 days. Against the naive range no interval excludes zero; naive has lower loss on month-ends at 1 and 10 days. Each turn appears at four horizons, so the cells are not independent.

**Ablation** (`turn_ablation.csv`, same walk-forward and calibration, p90 pinball on the same turns). The calendar flag alone is poor on month-ends (2.74 bp, coverage 48%). Adding the 60-day median does most of the work there (1.00 to 1.46 bp), though not on quarter-ends. ON RRP and TGA do not help consistently: worse on month-ends at 1, 5 and 10 days, better at 15, better or flat on quarter-ends. The last print at one day lowers loss from 1.14 to 0.92 bp on month-ends and from 1.18 to 0.76 bp on quarter-ends. Calibration raises month-end loss at 1 and 5 days and lowers it at 10 and 15, and lifts month-end 90th-percentile coverage from 73 to 80% raw to 90 to 98%.

**Smaller corrections.** Turns beyond 15 settlement days show no line. The live turn state uses ON RRP and TGA at the data cutoff. The rate-table count is computed. A test workflow runs on every push, and `requirements-lock.txt` pins the versions the tests passed with.

**Reported as found, not changed.** The 46% figure for 17 September 2019 is its share of the squared deviations of the raw spread from its sample mean; nine daily targets are capped at ±25 bp. The one-day DM gain is significant from 2024 (R² against AR(1) +0.129, p = 0.0002, 703 days) but not over the whole sample (+0.044, p = 0.26, 1,605 days), and the 2024 start was chosen after looking. On all month-end turns the daily model loses to naive over the full sample (2.80 against 2.50 bp) and wins from 2024 (3.59 against 4.53). Tree models in the rival table used fixed hyperparameters while the linear models were cross-validated, so they test those specifications, not tree methods in general. The December feature searches made more comparisons than the five flags the Bonferroni correction covers. The historical turn table converts spreads to SOFR with the realised Fed range, so its SOFR levels are conditional on the realised policy path. The carry backtest is a hypothetical allocation, not executed trades. Standardisation and the AR first stage are fitted before the inner time-series CV of the LASSO penalty, so inner folds share preprocessing; the outer walk-forward holdout is clean.

## Review of 21 December 2026

A second independent review (OpenAI Codex) audited the method and recalculated the published figures. Each finding below was checked against the code and the data before anything changed; all were confirmed.

**Future Fed decisions in the forward backtest.** The path copied the target day's realised `rate_change` and `rate_change_lag1` flags into every horizon, so a forecast made on 5 December 2025 for 12 December knew of the 10 December cut. 162 of the 7,973 forecasts at two days or more carried a future decision. The flags are now kept only when the decision had been announced by the morning the forecast is issued (`forward_backtest.known_policy`); later ones take the no-change scenario, as the live job does. The LASSO selects the flag rarely, so only 3 forecasts moved, by at most 0.78 bp, and every RMSE in the forward table moved by less than 0.001 bp. Rerunning the unchanged code on this machine moves 15-day coverage on ordinary days from 71.2% to 70.6%, a floating-point difference between machines, not a result of the fix.

**TGA before publication in the turn backtest.** Fixed as described under Turn quantiles. Alone, with the earlier specification, this moves the calibrated 90th-percentile pinball loss by at most 0.06 bp at any horizon and type.

**Model selection on the evaluation sample.** The last print at one day and the raw-or-calibrated median were both chosen after seeing the scores they were then reported with. Both choices are now made walk-forward (Turn quantiles, above). This moves the numbers more than the timing fixes, in both directions. The calibrated 90th-percentile pinball loss at 1, 5, 10 and 15 days goes from 0.92, 1.29, 1.36 and 1.36 bp to 0.87, 1.42, 1.08 and 1.34 on month-ends, and from 0.76, 1.30, 1.43 and 1.32 to 0.96, 1.47, 1.18 and 1.30 on quarter-ends. On quarter-ends the line now fails in 2 of 64 forecasts instead of 1. Against the naive range, still none of the eight paired bootstrap intervals excludes zero. Against the historical premium the model still has the lower mean loss everywhere, clearly on month-ends at 1, 10 and 15 days and quarter-ends at 1 day. The daily model's own design (two stages, a 500-day window, the ±25 bp cap) was also fixed after earlier backtests; it is not re-selected walk-forward, and its scores should be read with that in mind. The only fully untouched evidence is the live record that starts once a specification is frozen.

**Live horizon scoring.** The archive was scored against a different target from the backtest's; fixed as described under Forward-path archive. The error in published SOFR is now shown beside it.

**Archive provenance.** The archive is append-only and each new row records its code version and coefficient hash (Forward-path archive, above).

**Timing headline.** The Track record headline is now the count of forecasts ready by 10:00 a.m. ET on the settlement day, 0 of 27 on 21 December, not the count issued before the print, which a same-day nowcast always passes. No scheduling change was made: GitHub's scheduled runs start hours late (Live forecast, above), and a reliable morning run needs a scheduler the project does not have.

## Correction of 23 December 2026

**Calendar flags beyond one day ahead.** The live job builds the calendar flags of each future day in `forecast_next.target_flags`. It left out the settlement days between the as-of date and the target, so a later day of a month could look like the month's first, and a day after the 15th like the mid-month settlement day. The month-start and mid-month effects then stayed on for the rest of the month. The next-day forecast, the turn quantiles and the backtests were not affected: the first has no day in between, the other two take their flags from the full calendar. Month-end, quarter-end and year-end flags were right.

The error reached the forward path, the ordinary days it prices in the calculator, and the live record by horizon. In the archive to 22 December, 388 of 560 rows (one per as-of date and target) carried a wrong flag, 232 of them already scored, and it moved a forecast by at most 3.2 bp. It raised the forecasts in weeks when SOFR printed high, so it flattered the record. Recalculated with the right flags, on the prints to 21 December:

| days ahead | n | MAE, bp: as issued / corrected | gain over naive: as issued / corrected | 80% range coverage: as issued / corrected |
|---|---|---|---|---|
| 1 | 27 | 1.41 / 1.41 | +16% / +16% | 81% / 81% |
| 2 to 5 | 98 | 2.58 / 2.88 | +28% / +20% | 74% / 68% |
| 6 to 10 | 100 | 3.10 / 3.69 | +37% / +26% | 71% / 65% |
| 11 to 20 | 131 | 2.16 / 2.70 | +40% / +25% | 82% / 71% |

The archive keeps every forecast as it was issued, so the app's table still includes those rows and says so in its caption. `tests/test_forward.py` now checks the flags at all 20 horizons.

## Extensions left out for lack of time

The model forecasts the *size* of the deviation, and that is thrown away by a binary overnight decision. It should matter for the term choice, whether to lend overnight or out to a week or a month, where a few basis points compound over the term. Testing that needs term repo rates, which are not in the free sources used here.

Robust loss, Huber for instance, is the cleaner fix for the 2019 outlier than a fixed winsorising cap, but it sits outside what the course covers.

September 2019 is in the data but not in the backtest. The model needs 500 training days, so its first forecast is 20 May 2020 and the stress episodes of September 2019 and March 2020 fall inside the training window. They are documented as case studies rather than scored as forecasts. Shortening the training window would bring them in, at the cost of fitting the early model on a few hundred days.

## Status

Done (16 December 2026): SRF take-up refreshed daily, live bias, errors by day type; pre-month-end flag tested and not adopted.

Done (11 December 2026): second pass, above: the last print in the one-day turn fit, year-end history re-based, the inputs behind each turn line; window length and foreign reporting dates tested and not adopted.

Done (December 2026): the answer first; forward-path archive with backfill; issue time checked against print time; a confidence level from model disagreement, backtested and kept as a documented result (it does not help on turns).

Done earlier: data pipeline with no-look-ahead assertions; walk-forward two-stage LASSO with a Diebold-Mariano test against AR(1); carry backtest; 80% prediction intervals; rival specifications and permutation importance; the daily live forecast committed to the `data` branch by GitHub Actions; and the Streamlit app in English and French with the desk view, next turns, the term-versus-roll calculator and the Standing Repo Facility. The test suite runs the app through AppTest in both languages and themes.

## The administered-rate table

`data/fed_administered_rates.csv` holds one row per Federal Reserve implementation note, 15 of them, each with the effective date, the target range, the IORB (or IOER) rate, the ON RRP offering rate, and the URL of the note it was read from. It exists because the offsets are not stable and cannot be assumed.

IORB sits 0 bp below the top of the target range in early 2018, then 5, then 10, then 15, then 20 bp through late 2019 and early 2020, then back to 10 bp from June 2021. A flat 10 bp assumption, which an earlier version of this project used, is wrong on 713 of the 2,140 days, by up to 10 bp. ON RRP sits at the bottom of the range until September 2019, 5 bp below it to March 2020, at the bottom again, 5 bp above it from 17 June 2021, and back at the bottom from 19 December 2024.

Between notes the last note's offsets are carried forward and applied to that day's actual target range, so a rate change with no note of its own is handled. Two checks run on every build and both must pass: on each note's own effective date the range the note states must equal the range the NY Fed series carries, and the table must reproduce all 491 directly observed award rates. It does.

309 days, from 5 May 2022 to 4 November 2024, rely on an offset carried across a rate change no note in the table covers. That stretch is bounded by verified notes on both sides, at 17 March 2022 and 16 June 2022 before it and 27 July 2023 within it, plus the observed award rates from 5 November 2024.

Note that `spread_hi_bp` is SOFR minus the top of the target range, a published number, not a proxy for IORB. The IORB spread is `spread_iorb_bp`.

FRED times out from the author's network and is optional.

## LLM use

Claude (Anthropic), in chat and through Claude Code, was used for data collection, code drafting, debugging and exploratory analysis. OpenAI Codex was used on 16 December 2026 for an independent review of the repository, the forecast timing, the benchmarks and the reported results; its findings are listed under Peer review below, with what was confirmed and changed. No prompt log is committed.
