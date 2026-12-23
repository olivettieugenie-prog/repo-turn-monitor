"""Every user-facing string in the app, in English and French.

STRINGS[lang][key] holds one string per key. app.py reads the active language
from st.session_state["lang"] and looks every label up here, so adding or
rewording text means editing this file only. Both languages must carry the
same keys; tests/test_i18n.py checks that.

French text is written with ordinary spaces and passed through _fr_typography
once at import, which puts the no-break spaces French typesetting needs before
: ; ? ! % and between a number and its unit, so a line never breaks there.

num() formats a number for the active language: comma thousands and a decimal
point in English, a narrow no-break space for thousands and a decimal comma in
French.
"""
from __future__ import annotations

import re

LANGS = ("en", "fr")
LANG_NAMES = {"en": "English", "fr": "Français"}

NBSP = " "         # no-break space
NNBSP = " "        # narrow no-break space


def num(x: float, dec: int = 0, lang: str = "en", sign: bool = False) -> str:
    """Format x with `dec` decimals, thousands grouping and an optional sign."""
    s = f"{x:{'+' if sign else ''},.{dec}f}"
    if lang == "fr":
        s = s.replace(",", NNBSP).replace(".", ",")
    return s


def date_short(ts, lang: str = "en") -> str:
    """17 Sep 2019 / 17 sept. 2019, without depending on the system locale."""
    return f"{ts.day} {STRINGS[lang]['months'][ts.month - 1]} {ts.year}"


EN: dict[str, object] = {
    "page_title": "Repo turn monitor",
    "lang_label": "Language",
    "title": "What the next repo turn will cost",
    "intro": (
        "Forecasts of where SOFR will print against the top of the Fed's "
        "target range on the coming month-ends and quarter-ends, up to 15 "
        "settlement days ahead, with ranges tested on past turns. Ordinary days are "
        "shown for context only: beyond a few days the model adds nothing to a "
        "simple autoregression. Public data from the New York Fed and the US "
        "Treasury."
    ),
    "bp": "bp",
    "months": ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    "weekdays": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
    # dashboard step 2: short captions, tables, method, footer
    "turns_raw_median": (
        "† Raw median: calibration did not reduce its bias at the {h}-day "
        "horizon, where {above}% of past {kinds} printed above it."
    ),
    "turns_drivers": (
        "What moves the {date} line against an average past turn: {parts}."
    ),
    "drv_is_qe": "quarter-end {v} bp",
    "drv_rrp_bn_lag1": "ON RRP {v} bp",
    "drv_tga_bn_lag1": "TGA {v} bp",
    "drv_base_bp": "60-day median {v} bp",
    "drv_last_spread": "last print {v} bp",
    "turns_state": (
        "State: ON RRP {rrp} bn, TGA {tga} bn, 60-day median {base} bp. "
        "Calibrated quantiles at the horizon closest to the days left."
    ),
    "calc_note_short": (
        "{n} days, {k} settlement days, {t} turns; act/360; the stress case "
        "puts every day at its 90th percentile at once."
    ),
    "cap_short_calendar": (
        "SOFR minus the top of the range on each month-end, bp; Q quarter-end, "
        "Y year-end."
    ),
    "ch_turnmap": "Month-end prints, bp over the top of the range",
    "ch_next40": "Next 40 settlement days, forecast bp",
    "tt_month": "month",
    "tt_value": "bp over top",
    "tt_mark": "turn",
    "next40_ye": "year-end: no model",
    "cap_short_corridor": (
        "Daily: rates in the corridor, SOFR's position above the facility "
        "floor, ON RRP usage and SRF take-up."
    ),
    "ch_rrp_daily": "ON RRP usage, daily",
    "cap_short_model": ("Scores are walk-forward. The turn model also picks its inputs and its "
                        "median walk-forward; the daily model's design was fixed after seeing "
                        "backtest results, so its scores are not fully untouched. Method notes "
                        "are at the bottom."),
    "cap_short_carry": (
        "The point forecast earns nothing on the overnight choice: {edge} bp "
        "over AR(1), out of a whole prize of {prize} bp a year. So this is a "
        "risk monitor, not a source of alpha; its value is a range to budget "
        "against, priced in the next section."
    ),
    "tb_rmse": "Out-of-sample RMSE by year, bp",
    "naive_label": "Naive (yesterday's value)",
    "c_forecaster": "forecaster",
    "c_benchmark": "model against",
    "c_r2_bench": "R² vs benchmark",
    "g_turn_days": "turn days",
    "turns_vs_naive": (
        "Against a naive range at the {h}-day horizon, over {n} past {kinds}, "
        "the calibrated range {verdict}: pinball loss at p90 {pm} against "
        "{pn} bp for naive, with {cm}% of turns at or below p90 against {cn}% "
        "(target 90%)."
    ),
    "vs_beats": "beats it",
    "vs_loses": "does not beat it on loss but covers more",
    "vs_loses_both": "does not beat it",
    "tb_dm": "Diebold-Mariano test: model against each benchmark",
    "tb_cov": "80% interval coverage",
    "tb_turns": "Turn quantiles, raw and calibrated",
    "tb_rival": "Rival stage-two specifications",
    "c_year": "year",
    "c_period": "period",
    "c_group": "group",
    "c_n": "n",
    "c_r2": "R² vs AR(1)",
    "c_rmse": "RMSE, bp",
    "c_rmse_ar1": "RMSE AR(1), bp",
    "c_hln": "DM (HLN)",
    "c_p": "p, two-sided",
    "c_cover": "coverage",
    "c_below": "below",
    "c_above": "above",
    "c_width": "width, bp",
    "c_type": "type",
    "c_h": "horizon",
    "c_version": "version",
    "c_cov3": "coverage p50/p90/p95",
    "c_pin90": "pinball p90",
    "c_model": "stage-two model",
    "c_r2_all": "R², all",
    "c_r2_24": "R², 2024+",
    "v_raw": "raw",
    "v_cal": "calibrated",
    "g_all": "all",
    "g_me": "month-ends",
    "g_other": "other days",
    "g_qe": "quarter-ends",
    "g_me24": "month-ends, 2024+",
    "g_other24": "other days, 2024+",
    "p_undefined": "undefined",
    "method_title": "Method",
    "m_turns": "Next turns and term versus roll",
    "m_corridor": "Corridor and administered rates",
    "m_calendar": "Calendar pressure",
    "m_model": "Model, significance and intervals",
    "m_importance": "What the model uses",
    "m_carry": "The carry rule",
    "m_timing": "Data sources and publication timing",
    "timing_table": (
        "| series | source | published | used as |\n"
        "|---|---|---|---|\n"
        "| SOFR, percentiles, volume | NY Fed | about 8:00 a.m. ET next business day, revisable about 2:30 p.m. | day t |\n"
        "| EFFR and target range | NY Fed | about 9:00 a.m. ET next business day | day t |\n"
        "| ON RRP take-up and award rate | NY Fed | same day, after the 1:15 p.m. ET close | t − 1 |\n"
        "| SRF take-up | NY Fed | same day, after each operation | display only |\n"
        "| TGA closing balance | Daily Treasury Statement | 4:00 p.m. ET next business day | t − 1 |\n"
        "| Administered rates, SRF rate | FOMC implementation notes | 2:00 p.m. ET on decision day, effective next day | table |"
    ),
    "timing_note": (
        "The forecast for day D therefore exists only on the morning of D, once "
        "SOFR for D − 1 is out: it is a same-day nowcast, not a call made the "
        "evening before. In practice GitHub starts the scheduled job 1 to 22 "
        "hours late (median 7.5 hours over November 2026), so a forecast is "
        "often written after the trading day it covers. It never sees the "
        "outcome: SOFR for D is published at about 8:00 a.m. ET on D + 1, and "
        "the Track record tab checks every forecast against that time."
    ),
    "footer_sources": (
        "Sources: [NY Fed markets API](https://markets.newyorkfed.org/static/docs/markets-api.html) "
        "(SOFR, EFFR, ON RRP, SRF) · [Daily Treasury Statement]"
        "(https://fiscaldata.treasury.gov/datasets/daily-treasury-statement/) (TGA) · "
        "[FOMC implementation notes and calendar](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) "
        "· code and data: [github.com/olivettieugenie-prog/repo-turn-monitor]"
        "(https://github.com/olivettieugenie-prog/repo-turn-monitor)"
    ),
    "dl_title": "Download the tables as CSV",
    "dl_strip": "Market strip",
    "dl_turns": "Next turns",
    "dl_analogs": "Analogs",
    "dl_ye": "Past year-ends",
    "dl_r2": "RMSE by year",
    "dl_dm": "Diebold-Mariano",
    "dl_cov": "Interval coverage",
    "dl_turnscores": "Turn quantile scores",
    "dl_rival": "Rival specifications",
    "dl_importance": "Permutation importance",
    "dl_rules": "Carry rules",
    "dl_value_qe": "Range value, quarter-ends",
    "dl_value_me": "Range value, month-ends",
    "dl_next40": "Next 40 days path",
    "rivals": {
        "linear, main effects": "linear, main effects",
        "linear + interactions": "linear + interactions",
        "ridge + interactions": "ridge + interactions",
        "random forest": "random forest",
        "gradient boosting": "gradient boosting",
    },
    # client note under Next turns
    "note_kind_month-end": "Month-end",
    "note_kind_quarter-end": "Quarter-end",
    "note_kind_year-end": "Year-end",
    "client_line1": (
        "{Kind} is in {days} settlement days ({date}). Against the top of the "
        "target range the model expects about {q50} bp, with 90% of outcomes "
        "at or below {q90} bp."
    ),
    "client_line2": "Past {kinds} in similar conditions printed between {a} and {b} bp.",
    "client_line1_ye": (
        "{Kind} is in {days} settlement days ({date}). There is no model for "
        "year-ends."
    ),
    "client_line2_ye": (
        "Past year-ends in similar conditions printed between {a} and {b} bp "
        "against the top of the range: history, not a forecast."
    ),
    "client_title": "Client note",
    # forward pressure calendar and track record
    "nav_forward": "Forward",
    "fwd_title": "Forward pressure calendar",
    "fwd_none": "The forward path appears after the next run of the daily job.",
    "fwd_y_top": "bp vs top of range",
    "fwd_ctx": "context, AR decay",
    "fwd_turnq": "turn: p50–p95",
    "fwd_q_tt": "p50 / p90 / p95, bp",
    "fwd_caption": (
        "Turns show the calibrated turn quantiles because the pooled 80% range "
        "held only {tmin}–{tmax}% of past turns. Ordinary days are context: "
        "their R² against AR(1) is {r1} at 1 day, {r5} at 5 and {r10} at 10, "
        "so days beyond {days} are faded. ON RRP and TGA held at {date}."
    ),
    "tt_h": "day",
    "tt_range": "80% range, bp",
    "tt_sofr": "implied SOFR",
    "tt_cov": "tested coverage",
    "tt_status": "status",
    "track_title": "Next-day call, scored every day",
    "track_call": "Same-day call, {date}",
    "track_hit": "Hit rate {hit}% · scored days: {n} · since {start}.",
    "track_none_scored": "No forecast scored yet; the record started on {start}.",
    "track_note_title": "Morning note",
    "tr_target": "target",
    "tr_fc": "forecast, bp",
    "tr_range": "80% range",
    "tr_real": "realised, bp",
    "tr_hit": "in range",
    "yes": "yes",
    "no": "no",
    "dl_track": "Track record",
    "dl_forward": "Forward path",
    # dashboard header, links and market strip
    "hdr_asof": ("Rates to {rates} · ON RRP to {rrp} · TGA to {tga} · forecast for {target}, "
                 "run {run} (New York time)"),
    "hdr_asof_nolive": "Rates to {rates} · ON RRP to {rrp} · TGA to {tga} · no live forecast yet",
    "hdr_next": ("Next update: run scheduled {when} (New York time). GitHub often "
                 "starts it hours late."),
    "hdr_next_late": ("Next update: run was due {when} (New York time). GitHub has not "
                      "started it yet."),
    "hdr_delay": (
        "Data delay: SOFR and EFFR publish the next business day at about 8:00 "
        "and 9:00 ET, the TGA a day later. The job is scheduled at 14:37 UTC "
        "but GitHub often starts it hours late; every forecast is still "
        "issued before its print."
    ),
    "about_title": "About this page",
    "nav_label": "Sections",
    "nav_turns": "Turns",
    "nav_term_roll": "Term/Roll",
    "nav_corridor": "Corridor",
    "nav_calendar": "Calendar",
    "nav_model": "Model",
    "nav_carry": "Carry",
    "nav_value": "Value",
    "nav_method": "Method",
    "strip_sofr": "SOFR",
    "strip_effr": "EFFR",
    "strip_range": "Target range",
    "strip_award": "ON RRP award rate",
    "strip_srf_rate": "SRF rate",
    "strip_rrp": "ON RRP usage",
    "strip_tga": "TGA",
    "strip_srf_take": "SRF take-up",
    "strip_bn": "bn",
    "strip_tip": "{label}: last observation {date}, change since the previous one",
    "tt_col_date": "Date",
    "tt_col_type": "Type",
    "tt_col_days": "Days",
    "tt_col_p50": "p50, bp",
    "tt_col_p90": "p90, bp",
    "tt_col_p95": "p95, bp",
    "tt_col_sofr95": "SOFR at p95",
    "tt_col_cov": "Cov. %",
    "tt_col_n": "n",
    "tt_col_h": "Horizon",
    "turns_ye_cell": "history only",
    "turns_table_note": (
        "Calibrated quantiles of SOFR minus the top of the range at the horizon "
        "closest to the settlement days left; coverage is that horizon's "
        "walk-forward record (p50/p90/p95) over n past turns."
    ),
    "analog_pick": "Analogs for",
    # next turns
    "turns_title": "Next turns",
    "turns_intro": (
        "SOFR minus the top of the target range on each turn to year-end, "
        "from a quantile model of past month-ends and quarter-ends, calibrated "
        "on its own past errors, on today's scarcity state: ON RRP {rrp} bn, "
        "TGA {tga} bn, 60-day median spread {base} bp."
    ),
    "turn_month-end": "month-end",
    "turn_quarter-end": "quarter-end",
    "turn_year-end": "year-end",
    "turns_month-end": "month-ends",
    "turns_quarter-end": "quarter-ends",
    "turns_year-end": "year-ends",
    "turn_head": "**{date}**, {kind}",
    "turn_q50": "Median",
    "turn_q90": "90th percentile",
    "turn_q95": "95th percentile",
    "turn_level": "SOFR {v}%",
    "turn_cover": (
        "Calibrated at the {h}-day horizon, the closest to the {left} "
        "settlement days left. At that horizon, on {n} past {kinds}, the "
        "median was at or above the print on {c50}% of them, the 90th "
        "percentile on {c90}% and the 95th on {c95}%."
    ),
    "turn_none": "No turn left within the settlement calendar the app covers.",
    "turn_ye": (
        "No model: only {n} year-ends since 2018, too few to fit. The analogs "
        "below are history only."
    ),
    "analogs_title": "Closest past {kinds} by scarcity state",
    "an_date": "date",
    "an_rrp": "ON RRP, bn",
    "an_tga": "TGA, bn",
    "an_base": "median spread, bp",
    "an_dist": "distance",
    "an_print": "printed, bp",
    "an_p99": "99th pct, bp",
    "analogs_note": (
        "Printed is SOFR minus the top of the range that day; 99th pct is the "
        "99th percentile of that day's SOFR trades, same units. Distance is in "
        "standard deviations of past daily data."
    ),

    # term versus roll
    "calc_title": "Term or roll?",
    "calc_benchmark": "SOFR is a benchmark: a desk's own level differs by collateral and counterparty.",
    "calc_start": "Start",
    "calc_end": "End",
    "calc_quote": "Term repo quote, %",
    "calc_central": "Expected roll",
    "calc_p90": "Stress case (p90)",
    "calc_be": "Roll minus quote",
    "calc_be_p90": "Stress case minus quote",
    "calc_term": (
        "Terming out at {q}% is cheaper than the expected roll by {be} bp, and "
        "{be90} bp cheaper than the stress case."
    ),
    "calc_insure": (
        "Term at {q}% costs {be} bp more than the expected roll but {be90} bp "
        "less than the stress case: it is insurance against the turn."
    ),
    "calc_roll": "Rolling is cheaper even in the stress case, by {be90} bp.",
    "calc_fomc": (
        "The window touches the FOMC decision of {dates}. It cannot be priced "
        "without a policy path, so no verdict is given."
    ),
    "calc_ye_title": "Year-end of {date}: history, not a forecast",
    "calc_ye_stats": (
        "Past year-ends printed from {min} to {max} bp over the top of the "
        "range, median {med} bp ({n} years)."
    ),
    "calc_ye_be": (
        "With the year-end's {d} days included, the quote breaks even if the "
        "year-end prints at {be} bp over the top of the range."
    ),
    "calc_ye_rest": (
        "The figures below price the rest of the window, without the "
        "year-end; no verdict is given."
    ),
    "ye_year": "year",
    "ye_print": "printed, bp",
    "ye_premium": "over 60-day median, bp",
    "calc_early": "The first day that can be priced is {date}; move the start there or later.",
    "calc_empty": "The end must come after the start.",
    "calc_note": (
        "{n} calendar days over {k} settlement days (turns among them: {t}), act/360 "
        "on both legs. Ordinary days follow the two-stage forecast and its "
        "AR(1) decay; turns use the median and 90th percentile above. The "
        "stress case puts every day at its 90th percentile at once, as if "
        "every day were bad together: an upper reference, not the 90th "
        "percentile of the average."
    ),

    # desk view
    "desk_target": "Target date: **{target}**",
    "desk_forecast": "Deviation forecast",
    "desk_range": "80% range: {lo} to {hi} bp",
    "desk_sofr": "Implied SOFR",
    "desk_sofr_range": "80% range: {lo} to {hi}%",
    "desk_flags": "Calendar flags in play: {flags}",
    "desk_no_flags": "none",
    "desk_level": "{v} bn",
    "desk_level_help": "Level on {date}, with its change from the previous day",
    "flag_month_end": "month-end",
    "flag_quarter_end": "quarter-end",
    "flag_year_end": "year-end",
    "flag_mid_settle": "mid-month settlement",
    "flag_month_start": "month start",
    "flag_rate_change": "target-range change",
    "desk_asof": (
        "Run {run} New York time, on data to {asof}. Two-stage LASSO on the "
        "latest 500 days; the range comes from the last 250 forecast errors."
    ),
    "desk_stale": (
        "This forecast is out of date: it targets {target}, more than one "
        "business day ago. The daily job may have failed."
    ),
    "hero_unconfirmed": (
        "FOMC decision not yet in the rate table: this level assumes an "
        "unchanged target range."
    ),
    "desk_unconfirmed": (
        "{target} follows an FOMC decision that is not yet in the "
        "administered-rate table, so the implied SOFR assumes an unchanged "
        "target range."
    ),
    "note_line1": (
        "For {target}, the model puts SOFR {abs} bp {direction} its 60-day "
        "median position in the corridor, with an 80% range of {lo} to {hi} bp; "
        "that implies SOFR at {sofr}%."
    ),
    "note_flat": (
        "For {target}, the model puts SOFR in line with its 60-day median "
        "position in the corridor ({f} bp, 80% range {lo} to {hi} bp); that "
        "implies SOFR at {sofr}%."
    ),
    "dir_above": "above",
    "dir_below": "below",
    "note_line2_flags": (
        "In play: {flags}. ON RRP stands at {rrp} bn ({drrp} bn on the day) "
        "and the TGA at {tga} bn ({dtga} bn)."
    ),
    "note_line2_none": (
        "No calendar effect in play. ON RRP stands at {rrp} bn ({drrp} bn on "
        "the day) and the TGA at {tga} bn ({dtga} bn)."
    ),
    "desk_track": (
        "Live track record, {n} scored days since {start}: the 80% range held "
        "the outcome on {hit}% of them, and the RMSE is {rmse} bp against "
        "{rmse_ar1} bp for AR(1) on the same days."
    ),
    "desk_track_pending": (
        "Live track record started on {start}; {n} of 20 scored days so far. "
        "The hit rate and the RMSE against AR(1) appear from 20 days."
    ),
    "desk_src_local": "The data branch on GitHub could not be reached; showing the local copy.",
    "desk_none": (
        "No live forecast is available yet. It appears after the first run of "
        "the daily workflow."
    ),

    # stat tiles
    "tile_days": "SOFR days covered",
    "tile_days_help": "2 April 2018 to {last}, from the NY Fed API",
    "tile_skill": "Model skill vs AR(1), 2024+",
    "tile_skill_help": (
        "Out-of-sample R squared of the two-stage LASSO against an "
        "autoregression, rolling 500-day training window. Diebold-Mariano "
        "test: significant since 2024 (p = {p24}), not over the full period "
        "from May 2020 (R² {r2all}, p = {pall})."
    ),
    "tile_carry": "Carry from always lending",
    "tile_carry_help": (
        "Mean annualised pickup of overnight repo over the ON RRP facility, "
        "on the {days} out-of-sample decision days from May 2020"
    ),
    "tile_peak": "Carry on 17 Sep 2019",
    "tile_peak_help": (
        "The day the plumbing broke: SOFR printed 5.25% while the Fed's "
        "facility paid 2.00%. Normal range is about -10 to +30 bp."
    ),

    # 1. corridor
    "s1": "The corridor",
    "date_range": "Date range",
    "slider_format": "MMM YYYY",
    "series_sofr": "SOFR",
    "series_award": "ON RRP award rate",
    "series_srf": "SRF rate",
    "ch_srf": "Standing Repo Facility take-up",
    "ax_srf": "USD bn",
    "tt_srf": "SRF take-up, bn",
    "cap_srf": (
        "The dashed line is the Standing Repo Facility (SRF) rate, from the "
        "Fed's implementation notes, {n} since July 2021, each linked in "
        "data/srf_rates.csv: a minimum bid rate until October 2025 and a fixed "
        "full-allotment rate since December 2025, always at the top of the "
        "target range. The bars are daily take-up from the New York Fed "
        "markets API."
    ),
    "ax_percent": "percent",
    "ax_position": "SOFR − award, bp (clip {clip})",
    "tt_date": "date",
    "tt_series": "series",
    "tt_percent": "percent",
    "tt_carry": "carry, bp",
    "ch_band": "Shaded band is the FOMC target range",
    "ch_position": "Where SOFR sits above the facility floor",
    "cap1": (
        "The administered rates come from a table of 15 Federal Reserve "
        "implementation notes, each cited in the repository, because the "
        "offsets are not stable. ON RRP sat at the bottom of the range until "
        "September 2019, 5 bp below it through to March 2020, 5 bp above it "
        "from June 2021, and back at the bottom from 19 December 2024. The "
        "table reproduces all 491 directly observed award rates."
    ),

    # 2. calendar
    "s2": "Turn premiums vary across funding regimes",
    "ax_bp": "basis points",
    "ax_rrp": "USD bn, daily average",
    "tt_year": "year",
    "tt_premium": "premium, bp",
    "tt_rrp": "ON RRP, $bn",
    "ch_premium": "Month-end premium on the spread",
    "ch_rrp": "ON RRP usage",
    "cap2": (
        "Two charts rather than two axes on one. The month-end premium is "
        "about 9 to 13 bp in 2018 and 2019, essentially zero from 2020 to 2022 "
        "when ON RRP usage ran near $2.0tn, and returns as the facility "
        "drains. With the system awash with cash, month-end balance-sheet "
        "constraints had nothing to push against."
    ),

    # 3. skill
    "s3": "Does the model add anything to an autoregression?",
    "ax_r2": "out-of-sample R² vs AR(1)",
    "tt_r2": "R² vs AR(1)",
    "ch_r2": "Positive means the LASSO beat the autoregression",
    "cap3": (
        "Zero is a weak benchmark for this target and is not used. The "
        "trailing median removes the level of the spread but not a slow trend "
        "in it, so the deviation stays autocorrelated at 0.81 and an "
        "autoregression alone reaches R² 0.64 against zero. The bar direction "
        "carries the sign, so colour is not the only cue. The model loses in "
        "2020 and 2021 because the rolling window has to pass through the "
        "regime break before it adapts."
    ),
    "ch_fan": "Forecast, 80% interval and outcome",
    "ax_dev": "deviation, bp",
    "fan_inside": "inside the interval",
    "fan_outside": "outside",
    "tt_outcome": "outcome, bp",
    "tt_forecast": "forecast, bp",
    "tt_band": "80% interval, bp",
    "cap_fan": (
        "The last 250 days. The line is the two-stage forecast of the next day's deviation; the "
        "band runs from the 10th to the 90th percentile of the previous 250 "
        "forecast errors only, so it never sees the day it covers. Since May "
        "2021 it holds the outcome on {all}% of days, {other}% outside "
        "month-ends, but only {me}% on month-ends and {qe}% on quarter-ends, "
        "where errors are larger than the pooled errors suggest."
    ),
    "cap3_dm": (
        "Is the gain significant? A Diebold-Mariano test on squared errors, "
        "with a HAC variance, finds it significant from 2024 onwards "
        "(p = {p24}) but not over the whole period from May 2020 (p = {pall}): "
        "the losses of 2020 offset the later gains."
    ),

    # 3b. importance
    "s3b": "What is the model actually using?",
    "kind_one": "one at a time",
    "kind_group": "shuffled as a group",
    "ax_rmse": "increase in out-of-sample RMSE, bp",
    "tt_predictor": "predictor",
    "tt_rmse": "RMSE increase, bp",
    "tt_p10": "10th percentile, bp",
    "tt_p90": "90th percentile, bp",
    "ch_importance": "Scramble a predictor and see how much worse the forecast gets",
    # Group names from permutation_importance.csv. Single predictors keep
    # their variable names, which are the same in both languages.
    "groups": {
        "calendar, all five": "calendar, all five",
        "month/quarter/year nest": "month/quarter/year nest",
        "dispersion pair": "dispersion pair",
        "rate-change pair": "rate-change pair",
        "balance sheet, all four": "balance sheet, all four",
    },
    "cap3b": (
        "Shuffled in blocks of 21 days so the serial structure survives, 30 "
        "times each; whiskers span the 10th to 90th percentile of those "
        "repeats. Correlated predictors are also shuffled together, because "
        "the calendar flags are nested: every quarter-end is a month-end and "
        "every year-end is a quarter-end, so one at a time they cover for each "
        "other. The four balance-sheet variables contribute nothing even "
        "jointly, at −0.005 bp. Negative means the shuffle happened to help, "
        "which is noise."
    ),

    # 4. money
    "s4": "Is the skill worth any money? No",
    "s4_intro": (
        "Place tomorrow's overnight cash in repo at SOFR or at the facility at "
        "the award rate, decided the day before. The carry splits exactly into "
        "`base + deviation + corridor`, and base and corridor are both known a "
        "day ahead. So the benchmark that matters is a rule given only the "
        "known part, not passive always-lend, which would credit the model for "
        "the corridor."
    ),
    "col_rule": "rule",
    "col_net": "net bp",
    "col_vs_always": "vs always-lend",
    "col_vs_known": "vs known-only",
    "rule_always": "always lend",
    "rule_known": "known only, no model",
    "rule_ar1": "AR(1)",
    "rule_lasso": "two-stage LASSO",
    "rule_perfect": "perfect foresight",
    "s5": "What the range is worth",
    "s5_cap": (
        "The 90% line read as the highest fixed rate to accept for a turn: "
        "cushion is what locking at it overpays, overshoot what rolling loses "
        "when it fails. Per turn, in bp and USD on $1bn."
    ),
    "m_value": "What the range is worth",
    "s5_intro": (
        "Read the 90% line as a break-even: the highest fixed rate a borrower "
        "who must fund over the turn should accept. **Cushion** is what locking "
        "at the line overpays when the turn prints below it; **overshoot** is "
        "what rolling loses when the turn prints above it. Out-of-sample turns "
        "from 2020, per turn, in bp and in USD on $1bn (a Friday turn carries "
        "three nights)."
    ),
    "s5_read": (
        "On quarter-ends the model's line failed {m_miss} times in {n} forecasts "
        "(worst {m_worst} bp); the naive line failed {v_miss} times (worst "
        "{v_worst} bp). The price of that safety is the cushion: {m_cush} bp on "
        "average against {v_cush} bp."
    ),
    "s5_caveat": (
        "Not a P&L: public data has no term repo quotes, and SOFR is a "
        "benchmark, not a dealable rate."
    ),
    "tv_qe": "Quarter-ends",
    "tv_me": "Month-ends",
    "tv_h": "h",
    "tv_method": "line",
    "tv_hits": "held",
    "tv_cush": "cushion bp",
    "tv_over": "overshoot bp",
    "tv_worst": "worst bp",
    "tv_cush_usd": "cushion $/bn",
    "tv_over_usd": "overshoot $/bn",
    "tv_model": "model",
    "tv_naive": "naive",
    "conclusion": (
        "The entire opportunity is **{prize} bp** of annualised yield. A rule "
        "with no model captures two thirds of it, and the LASSO's margin over "
        "an autoregression is {edge} bp, which is nothing. At a 1 bp switching "
        "cost the LASSO falls behind AR(1), {lasso1} against {ar1_1}. The Fed's "
        "two facilities bound the corridor so tightly that the overnight "
        "placement decision has almost no money in it. In 2022 always-lend "
        "gave up 1.55 bp against the facility and every smarter rule merely "
        "returns to zero, which is why about $2.0tn sat at ON RRP: not "
        "chasing carry, but because the facility simply paid more."
    ),
    "sources": (
        "Sources: SOFR, EFFR with the FOMC target range, and ON RRP operations "
        "from the Federal Reserve Bank of New York markets API. Treasury "
        "General Account from the US Treasury Fiscal Data API. "
        "Administered-rate offsets read from Federal Reserve implementation "
        "notes. Built with pandas and scikit-learn; no paid data. Limitations "
        "and the extensions left out are in docs/research-notes.md in the "
        "repository."
    ),
}

FR: dict[str, object] = {
    "page_title": "Moniteur des fins de mois repo",
    "lang_label": "Langue",
    "title": "Ce que coûtera le prochain passage de fin de mois sur le repo",
    "intro": (
        "Prévisions du niveau du SOFR par rapport au haut de la fourchette "
        "cible de la Fed pour les prochaines fins de mois et de trimestre, "
        "jusqu'à 15 jours de règlement à l'avance, avec des fourchettes testées sur "
        "les passages passés. Les jours ordinaires sont affichés pour "
        "contexte : au-delà de quelques jours, le modèle n'apporte rien de plus "
        "qu'une simple autorégression. Données publiques de la Fed de New York "
        "et du Trésor américain."
    ),
    "bp": "pb",
    "months": ["janv.", "févr.", "mars", "avr.", "mai", "juin",
               "juil.", "août", "sept.", "oct.", "nov.", "déc."],
    "weekdays": ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."],
    "turns_raw_median": (
        "† Médiane brute : la calibration n'a pas réduit son biais à l'horizon "
        "de {h} jours, où {above} % des {kinds} passées se sont fixées au-dessus."
    ),
    "turns_drivers": (
        "Ce qui écarte la ligne du {date} d'une échéance passée moyenne : {parts}."
    ),
    "drv_is_qe": "fin de trimestre {v} pb",
    "drv_rrp_bn_lag1": "ON RRP {v} pb",
    "drv_tga_bn_lag1": "TGA {v} pb",
    "drv_base_bp": "médiane 60 jours {v} pb",
    "drv_last_spread": "dernier fixing {v} pb",
    "turns_state": (
        "État : ON RRP {rrp} Md, TGA {tga} Md, médiane sur 60 jours {base} pb. "
        "Quantiles calibrés à l'horizon le plus proche des jours restants."
    ),
    "calc_note_short": (
        "{n} jours, {k} jours de règlement, {t} échéances ; exact/360 ; le "
        "stress place chaque jour à son 90e centile en même temps."
    ),
    "cap_short_calendar": (
        "SOFR moins le haut de la fourchette à chaque fin de mois, en pb ; Q fin "
        "de trimestre, Y fin d'année."
    ),
    "ch_turnmap": "Fins de mois, pb au-dessus du haut de la fourchette",
    "ch_next40": "40 prochains jours de règlement, prévision en pb",
    "tt_month": "mois",
    "tt_value": "pb vs haut",
    "tt_mark": "échéance",
    "next40_ye": "fin d'année : pas de modèle",
    "cap_short_corridor": (
        "Quotidien : taux dans le corridor, position du SOFR au-dessus du "
        "plancher, recours à l'ON RRP et à la SRF."
    ),
    "ch_rrp_daily": "Recours à l'ON RRP, quotidien",
    "cap_short_model": ("Les scores sont glissants. Le modèle d'échéance choisit aussi ses "
                        "variables et sa médiane en glissant ; la forme du modèle quotidien a été "
                        "fixée après avoir vu des résultats de backtest, ses scores ne sont donc "
                        "pas entièrement vierges. Les notes de méthode figurent en bas de page."),
    "cap_short_carry": (
        "La prévision ponctuelle ne rapporte rien sur le choix au jour le jour : "
        "{edge} pb de plus que l'AR(1), sur une opportunité totale de {prize} pb "
        "par an. C'est donc un outil de suivi du risque, pas une source "
        "d'alpha ; sa valeur est une fourchette sur laquelle bâtir un budget, "
        "chiffrée dans la section suivante."
    ),
    "tb_rmse": "RMSE hors échantillon par année, pb",
    "naive_label": "Naïf (valeur de la veille)",
    "c_forecaster": "prévision",
    "c_benchmark": "modèle face à",
    "c_r2_bench": "R² vs référence",
    "g_turn_days": "jours d'échéance",
    "turns_vs_naive": (
        "Face à un intervalle naïf à l'horizon de {h} jours, sur {n} {kinds} "
        "passées, l'intervalle calibré {verdict} : perte pinball au p90 de {pm} "
        "contre {pn} pb pour le naïf, avec {cm} % des échéances au niveau du p90 "
        "ou en dessous contre {cn} % (cible 90 %)."
    ),
    "vs_beats": "fait mieux",
    "vs_loses": "fait moins bien en perte mais couvre davantage",
    "vs_loses_both": "fait moins bien",
    "tb_dm": "Test de Diebold-Mariano : modèle face à chaque référence",
    "tb_cov": "Couverture de l'intervalle à 80 %",
    "tb_turns": "Quantiles d'échéance, bruts et calibrés",
    "tb_rival": "Spécifications concurrentes de la deuxième étape",
    "c_year": "année",
    "c_period": "période",
    "c_group": "groupe",
    "c_n": "n",
    "c_r2": "R² face à l'AR(1)",
    "c_rmse": "RMSE, pb",
    "c_rmse_ar1": "RMSE AR(1), pb",
    "c_hln": "DM (HLN)",
    "c_p": "p, bilatéral",
    "c_cover": "couverture",
    "c_below": "en dessous",
    "c_above": "au-dessus",
    "c_width": "largeur, pb",
    "c_type": "type",
    "c_h": "horizon",
    "c_version": "version",
    "c_cov3": "couverture p50/p90/p95",
    "c_pin90": "perte pinball p90",
    "c_model": "modèle de deuxième étape",
    "c_r2_all": "R², ensemble",
    "c_r2_24": "R², 2024+",
    "v_raw": "brut",
    "v_cal": "calibré",
    "g_all": "ensemble",
    "g_me": "fins de mois",
    "g_other": "autres jours",
    "g_qe": "fins de trimestre",
    "g_me24": "fins de mois, 2024+",
    "g_other24": "autres jours, 2024+",
    "p_undefined": "non défini",
    "method_title": "Méthode",
    "m_turns": "Prochaines échéances et terme ou renouvellement",
    "m_corridor": "Corridor et taux administrés",
    "m_calendar": "Effets de calendrier",
    "m_model": "Modèle, significativité et intervalles",
    "m_importance": "Ce qu'utilise le modèle",
    "m_carry": "La règle de portage",
    "m_timing": "Sources et horaires de publication",
    "timing_table": (
        "| série | source | publication | utilisée comme |\n"
        "|---|---|---|---|\n"
        "| SOFR, centiles, volume | Fed de New York | vers 8 h (New York) le jour ouvré suivant, révisable vers 14 h 30 | jour t |\n"
        "| EFFR et fourchette cible | Fed de New York | vers 9 h (New York) le jour ouvré suivant | jour t |\n"
        "| Recours et taux servi ON RRP | Fed de New York | le jour même, après la clôture de 13 h 15 | t − 1 |\n"
        "| Recours à la SRF | Fed de New York | le jour même, après chaque opération | affichage seul |\n"
        "| Solde de clôture du TGA | Daily Treasury Statement | 16 h (New York) le jour ouvré suivant | t − 1 |\n"
        "| Taux administrés, taux SRF | notes de mise en œuvre du FOMC | 14 h le jour de la décision, effectif le lendemain | tableau |"
    ),
    "timing_note": (
        "La prévision du jour D n'existe donc que le matin de D, une fois le "
        "SOFR de D − 1 publié : c'est une estimation du jour même, pas une "
        "décision prise la veille au soir. En pratique, GitHub lance la tâche "
        "programmée avec 1 à 22 heures de retard (7,5 heures en médiane en "
        "novembre 2026), si bien qu'une prévision est souvent écrite après la "
        "séance qu'elle couvre. Elle ne voit jamais le résultat : le SOFR de D "
        "est publié vers 8 h (heure de New York) le jour D + 1, et l'onglet "
        "Suivi vérifie chaque prévision par rapport à cette heure."
    ),
    "footer_sources": (
        "Sources : [API des marchés de la Fed de New York](https://markets.newyorkfed.org/static/docs/markets-api.html) "
        "(SOFR, EFFR, ON RRP, SRF) · [Daily Treasury Statement]"
        "(https://fiscaldata.treasury.gov/datasets/daily-treasury-statement/) (TGA) · "
        "[notes de mise en œuvre et calendrier du FOMC](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) "
        "· code et données : [github.com/olivettieugenie-prog/repo-turn-monitor]"
        "(https://github.com/olivettieugenie-prog/repo-turn-monitor)"
    ),
    "dl_title": "Télécharger les tableaux en CSV",
    "dl_strip": "Bandeau de marché",
    "dl_turns": "Prochaines échéances",
    "dl_analogs": "Analogues",
    "dl_ye": "Fins d'année passées",
    "dl_r2": "RMSE par année",
    "dl_dm": "Diebold-Mariano",
    "dl_cov": "Couverture de l'intervalle",
    "dl_turnscores": "Scores des quantiles d'échéance",
    "dl_rival": "Spécifications concurrentes",
    "dl_importance": "Importance par permutation",
    "dl_rules": "Règles de portage",
    "dl_value_qe": "Valeur de la fourchette, fins de trimestre",
    "dl_value_me": "Valeur de la fourchette, fins de mois",
    "dl_next40": "Trajectoire des 40 jours",
    "rivals": {
        "linear, main effects": "linéaire, effets principaux",
        "linear + interactions": "linéaire + interactions",
        "ridge + interactions": "ridge + interactions",
        "random forest": "forêt aléatoire",
        "gradient boosting": "gradient boosting",
    },
    "note_kind_month-end": "La fin de mois",
    "note_kind_quarter-end": "La fin de trimestre",
    "note_kind_year-end": "La fin d'année",
    "client_line1": (
        "{Kind} tombe dans {days} jours de règlement ({date}). Par rapport au "
        "haut de la fourchette cible, le modèle anticipe environ {q50} pb, avec "
        "90 % des réalisations attendues à {q90} pb ou moins."
    ),
    "client_line2": (
        "Les {kinds} passées dans des conditions comparables se sont fixées "
        "entre {a} et {b} pb."
    ),
    "client_line1_ye": (
        "{Kind} tombe dans {days} jours de règlement ({date}). Il n'existe pas "
        "de modèle pour les fins d'année."
    ),
    "client_line2_ye": (
        "Les fins d'année passées dans des conditions comparables se sont "
        "fixées entre {a} et {b} pb par rapport au haut de la fourchette : "
        "historique, pas une prévision."
    ),
    "client_title": "Note client",
    "nav_forward": "À venir",
    "fwd_title": "Calendrier de pression à venir",
    "fwd_none": "La trajectoire apparaîtra après la prochaine exécution de la tâche quotidienne.",
    "fwd_y_top": "pb vs haut de la fourchette",
    "fwd_ctx": "contexte, décroissance AR",
    "fwd_turnq": "échéance : p50–p95",
    "fwd_q_tt": "p50 / p90 / p95, pb",
    "fwd_caption": (
        "Les échéances portent les quantiles calibrés, car l'intervalle commun à "
        "80 % n'a contenu que {tmin}–{tmax} % des échéances passées. Les jours "
        "ordinaires sont du contexte : leur R² face à l'AR(1) vaut {r1} à "
        "1 jour, {r5} à 5 et {r10} à 10, d'où l'estompage au-delà de {days} "
        "jours. ON RRP et TGA figés au {date}."
    ),
    "tt_h": "jour",
    "tt_range": "intervalle à 80 %, pb",
    "tt_sofr": "SOFR implicite",
    "tt_cov": "couverture testée",
    "tt_status": "statut",
    "track_title": "Prévision du lendemain, évaluée chaque jour",
    "track_call": "Prévision du jour, {date}",
    "track_hit": "Taux de réussite {hit} % · jours évalués : {n} · depuis le {start}.",
    "track_none_scored": "Aucune prévision évaluée pour l'instant ; l'historique a commencé le {start}.",
    "track_note_title": "Note du matin",
    "tr_target": "cible",
    "tr_fc": "prévision, pb",
    "tr_range": "intervalle à 80 %",
    "tr_real": "réalisé, pb",
    "tr_hit": "dans l'intervalle",
    "yes": "oui",
    "no": "non",
    "dl_track": "Historique",
    "dl_forward": "Trajectoire à venir",
    "hdr_asof": ("Taux au {rates} · ON RRP au {rrp} · TGA au {tga} · prévision pour le {target}, "
                 "calculée le {run} (heure de New York)"),
    "hdr_asof_nolive": ("Taux au {rates} · ON RRP au {rrp} · TGA au {tga} · pas encore de "
                        "prévision en conditions réelles"),
    "hdr_next": ("Prochaine mise à jour : calcul programmé le {when} (heure de New York). "
                 "GitHub le lance souvent avec des heures de retard."),
    "hdr_next_late": ("Prochaine mise à jour : calcul prévu le {when} (heure de New York). "
                      "GitHub ne l'a pas encore lancé."),
    "hdr_delay": (
        "Délai des données : SOFR et EFFR sont publiés le jour ouvré suivant "
        "vers 8 h et 9 h (heure de New York), le TGA un jour plus tard. La "
        "tâche est programmée à 14 h 37 UTC mais GitHub la lance souvent avec "
        "des heures de retard ; chaque prévision reste émise avant sa "
        "publication."
    ),
    "about_title": "À propos de cette page",
    "nav_label": "Sections",
    "nav_turns": "Échéances",
    "nav_term_roll": "Terme/JJ",
    "nav_corridor": "Corridor",
    "nav_calendar": "Calendrier",
    "nav_model": "Modèle",
    "nav_carry": "Portage",
    "nav_value": "Valeur",
    "nav_method": "Méthode",
    "strip_sofr": "SOFR",
    "strip_effr": "EFFR",
    "strip_range": "Fourchette cible",
    "strip_award": "Taux servi ON RRP",
    "strip_srf_rate": "Taux SRF",
    "strip_rrp": "Recours ON RRP",
    "strip_tga": "TGA",
    "strip_srf_take": "Recours SRF",
    "strip_bn": "Md",
    "strip_tip": "{label} : dernière observation le {date}, variation sur la précédente",
    "tt_col_date": "Date",
    "tt_col_type": "Type",
    "tt_col_days": "Jours",
    "tt_col_p50": "p50, pb",
    "tt_col_p90": "p90, pb",
    "tt_col_p95": "p95, pb",
    "tt_col_sofr95": "SOFR au p95",
    "tt_col_cov": "Couv. %",
    "tt_col_n": "n",
    "tt_col_h": "Horizon",
    "turns_ye_cell": "historique seul",
    "turns_table_note": (
        "Quantiles calibrés de SOFR moins le haut de la fourchette, à l'horizon "
        "le plus proche des jours de règlement restants ; la couverture est "
        "l'historique hors échantillon de cet horizon (p50/p90/p95) sur n échéances passées."
    ),
    "analog_pick": "Analogues pour",
    "turns_title": "Prochaines échéances",
    "turns_intro": (
        "SOFR moins le haut de la fourchette cible à chaque échéance d'ici la "
        "fin d'année, selon un modèle de quantiles estimé sur les fins de mois "
        "et de trimestre passées, calibré sur ses propres erreurs passées, à "
        "l'état de rareté actuel : ON RRP {rrp} Md USD, TGA {tga} Md USD, "
        "écart médian sur 60 jours {base} pb."
    ),
    "turn_month-end": "fin de mois",
    "turn_quarter-end": "fin de trimestre",
    "turn_year-end": "fin d'année",
    "turns_month-end": "fins de mois",
    "turns_quarter-end": "fins de trimestre",
    "turns_year-end": "fins d'année",
    "turn_head": "**{date}**, {kind}",
    "turn_q50": "Médiane",
    "turn_q90": "90e centile",
    "turn_q95": "95e centile",
    "turn_level": "SOFR {v} %",
    "turn_cover": (
        "Calibré à l'horizon de {h} jours, le plus proche des {left} jours de "
        "règlement restants. À cet horizon, sur {n} {kinds} passées, la "
        "médiane était au-dessus ou au niveau du taux fixé dans {c50} % des "
        "cas, le 90e centile dans {c90} % et le 95e dans {c95} %."
    ),
    "turn_none": "Plus aucune échéance dans le calendrier de règlement couvert par l'application.",
    "turn_ye": (
        "Pas de modèle : seulement {n} fins d'année depuis 2018, trop peu pour "
        "une estimation. Les analogues ci-dessous sont donnés à titre "
        "historique uniquement."
    ),
    "analogs_title": "Analogues historiques les plus proches par état de rareté ({kinds})",
    "an_date": "date",
    "an_rrp": "ON RRP, Md",
    "an_tga": "TGA, Md",
    "an_base": "écart médian, pb",
    "an_dist": "distance",
    "an_print": "fixé, pb",
    "an_p99": "99e centile, pb",
    "analogs_note": (
        "Fixé : SOFR moins le haut de la fourchette ce jour-là ; 99e centile : "
        "celui des transactions SOFR du jour, dans la même unité. La distance "
        "est exprimée en écarts-types des données quotidiennes passées."
    ),

    "calc_title": "Terme ou renouvellement au jour le jour ?",
    "calc_benchmark": (
        "Le SOFR est un taux de référence : le niveau propre à chaque desk "
        "varie selon la garantie et la contrepartie."
    ),
    "calc_start": "Début",
    "calc_end": "Fin",
    "calc_quote": "Cotation de pension à terme, %",
    "calc_central": "Renouvellement attendu",
    "calc_p90": "Stress (90e centile)",
    "calc_be": "Écart à la cotation",
    "calc_be_p90": "Écart en stress",
    "calc_term": (
        "Emprunter à terme à {q} % coûte {be} pb de moins que le "
        "renouvellement attendu, et {be90} pb de moins que le scénario de "
        "stress."
    ),
    "calc_insure": (
        "Le terme à {q} % coûte {be} pb de plus que le renouvellement attendu, "
        "mais {be90} pb de moins que le scénario de stress : c'est une "
        "assurance contre l'échéance."
    ),
    "calc_roll": "Le renouvellement au jour le jour reste moins cher même en stress, de {be90} pb.",
    "calc_fomc": (
        "La fenêtre touche la décision du FOMC du {dates}. Elle ne peut pas "
        "être évaluée sans trajectoire de politique monétaire ; aucune "
        "conclusion n'est donnée."
    ),
    "calc_ye_title": "Fin d'année du {date} : historique, pas une prévision",
    "calc_ye_stats": (
        "Les fins d'année passées se sont fixées entre {min} et {max} pb "
        "au-dessus du haut de la fourchette, médiane {med} pb ({n} années)."
    ),
    "calc_ye_be": (
        "En incluant les {d} jours de la fin d'année, la cotation est à "
        "l'équilibre si la fin d'année se fixe à {be} pb au-dessus du haut de "
        "la fourchette."
    ),
    "calc_ye_rest": (
        "Les chiffres ci-dessous évaluent le reste de la fenêtre, hors fin "
        "d'année ; aucune conclusion n'est donnée."
    ),
    "ye_year": "année",
    "ye_print": "fixé, pb",
    "ye_premium": "au-dessus de la médiane 60 j, pb",
    "calc_early": "Le premier jour évaluable est le {date} ; décaler le début à cette date ou après.",
    "calc_empty": "La fin doit suivre le début.",
    "calc_note": (
        "{n} jours calendaires sur {k} jours de règlement (échéances : {t}), "
        "base exact/360 des deux côtés. Les jours ordinaires "
        "suivent la prévision en deux étapes et la décroissance de son AR(1) ; "
        "les échéances utilisent la médiane et le 90e centile ci-dessus. Le "
        "scénario de stress place chaque jour à son 90e centile en même temps, "
        "comme si tous les jours étaient défavorables à la fois : c'est une "
        "borne de référence, pas le 90e centile de la moyenne."
    ),

    "desk_target": "Date cible : **{target}**",
    "desk_forecast": "Déviation prévue",
    "desk_range": "Intervalle à 80 % : {lo} à {hi} pb",
    "desk_sofr": "SOFR implicite",
    "desk_sofr_range": "Intervalle à 80 % : {lo} à {hi} %",
    "desk_flags": "Effets de calendrier en jeu : {flags}",
    "desk_no_flags": "aucun",
    "desk_level": "{v} Md USD",
    "desk_level_help": "Niveau au {date}, avec sa variation sur la veille",
    "flag_month_end": "fin de mois",
    "flag_quarter_end": "fin de trimestre",
    "flag_year_end": "fin d'année",
    "flag_mid_settle": "règlement de mi-mois",
    "flag_month_start": "début de mois",
    "flag_rate_change": "changement de fourchette cible",
    "desk_asof": (
        "Calcul du {run}, heure de New York, sur les données au {asof}. LASSO "
        "en deux étapes sur les 500 derniers jours ; l'intervalle provient des "
        "250 dernières erreurs de prévision."
    ),
    "desk_stale": (
        "Cette prévision n'est plus à jour : elle porte sur le {target}, il y a "
        "plus d'un jour ouvré. La tâche quotidienne a peut-être échoué."
    ),
    "hero_unconfirmed": (
        "Décision du FOMC absente du tableau des taux : ce niveau suppose une "
        "fourchette cible inchangée."
    ),
    "desk_unconfirmed": (
        "Le {target} suit une décision du FOMC qui ne figure pas encore dans "
        "le tableau des taux administrés ; le SOFR implicite suppose une "
        "fourchette cible inchangée."
    ),
    "note_line1": (
        "Pour le {target}, le modèle situe le SOFR {abs} pb {direction} de sa "
        "position médiane sur 60 jours dans le corridor, avec un intervalle à "
        "80 % de {lo} à {hi} pb, soit un SOFR implicite de {sofr} %."
    ),
    "note_flat": (
        "Pour le {target}, le modèle situe le SOFR en ligne avec sa position "
        "médiane sur 60 jours dans le corridor ({f} pb, intervalle à 80 % de "
        "{lo} à {hi} pb), soit un SOFR implicite de {sofr} %."
    ),
    "dir_above": "au-dessus",
    "dir_below": "en dessous",
    "note_line2_flags": (
        "En jeu : {flags}. L'ON RRP s'établit à {rrp} Md USD ({drrp} Md sur la "
        "journée) et le TGA à {tga} Md USD ({dtga} Md)."
    ),
    "note_line2_none": (
        "Aucun effet de calendrier en jeu. L'ON RRP s'établit à {rrp} Md USD "
        "({drrp} Md sur la journée) et le TGA à {tga} Md USD ({dtga} Md)."
    ),
    "desk_track": (
        "Historique en conditions réelles, {n} jours évalués depuis le "
        "{start} : l'intervalle à 80 % a contenu la réalisation {hit} % du "
        "temps, pour une RMSE de {rmse} pb contre {rmse_ar1} pb pour l'AR(1) "
        "sur les mêmes jours."
    ),
    "desk_track_pending": (
        "Historique en conditions réelles commencé le {start} ; {n} jours "
        "évalués sur 20. Le taux de couverture et la RMSE face à l'AR(1) "
        "s'afficheront à partir de 20 jours."
    ),
    "desk_src_local": "La branche data sur GitHub est injoignable ; affichage de la copie locale.",
    "desk_none": (
        "Aucune prévision en conditions réelles n'est encore disponible. Elle "
        "apparaîtra après la première exécution de la tâche quotidienne."
    ),

    "tile_days": "Jours de SOFR couverts",
    "tile_days_help": "Du 2 avril 2018 au {last}, via l'API de la Fed de New York",
    "tile_skill": "Apport du modèle face à l'AR(1), 2024+",
    "tile_skill_help": (
        "R² hors échantillon du LASSO en deux étapes par rapport à un modèle "
        "autorégressif, fenêtre d'estimation glissante de 500 jours. Test de "
        "Diebold-Mariano : gain significatif depuis 2024 (p = {p24}), mais pas "
        "sur l'ensemble de la période depuis mai 2020 (R² {r2all}, p = {pall})."
    ),
    "tile_carry": "Portage du prêt systématique",
    "tile_carry_help": (
        "Surplus annualisé moyen du repo au jour le jour sur la facilité "
        "ON RRP, sur les {days} jours de décision hors échantillon depuis mai 2020"
    ),
    "tile_peak": "Portage le 17 sept. 2019",
    "tile_peak_help": (
        "Le jour où la mécanique du marché a cédé : le SOFR s'est fixé à "
        "5,25 % alors que la facilité de la Fed rémunérait à 2,00 %. La plage "
        "habituelle va d'environ -10 à +30 pb."
    ),

    "s1": "Le corridor",
    "date_range": "Période",
    "slider_format": "MM/YYYY",
    "series_sofr": "SOFR",
    "series_award": "Taux servi ON RRP",
    "series_srf": "Taux SRF",
    "ch_srf": "Recours à la facilité permanente de pension",
    "ax_srf": "Md USD",
    "tt_srf": "recours à la SRF, Md",
    "cap_srf": (
        "La ligne en tirets est le taux de la facilité permanente de prise en "
        "pension (Standing Repo Facility, SRF), tiré des notes de mise en œuvre "
        "de la Fed, {n} depuis juillet 2021, chacune référencée dans "
        "data/srf_rates.csv : un taux minimal de soumission jusqu'en octobre "
        "2025, puis un taux fixe à allocation intégrale depuis décembre 2025, "
        "toujours égal au haut de la fourchette cible. Les barres donnent le "
        "recours quotidien, issu de l'API des marchés de la Fed de New York."
    ),
    "ax_percent": "en %",
    "ax_position": "SOFR − taux servi, pb (écrêté {clip})",
    "tt_date": "date",
    "tt_series": "série",
    "tt_percent": "en %",
    "tt_carry": "portage, pb",
    "ch_band": "Zone ombrée : fourchette cible du FOMC",
    "ch_position": "Le SOFR au-dessus du plancher de la facilité",
    "cap1": (
        "Les taux administrés proviennent d'un tableau de 15 notes de mise en "
        "œuvre de la Réserve fédérale, chacune citée dans le dépôt, car les "
        "écarts ne sont pas stables. L'ON RRP se situait au bas de la "
        "fourchette jusqu'en septembre 2019, 5 pb en dessous jusqu'en mars "
        "2020, 5 pb au-dessus à partir de juin 2021, puis de nouveau au bas de "
        "la fourchette depuis le 19 décembre 2024. Le tableau reproduit les "
        "491 taux servis observés directement."
    ),

    "s2": "Les primes d'échéance varient selon le régime de liquidité",
    "ax_bp": "points de base",
    "ax_rrp": "Md USD, moyenne quotidienne",
    "tt_year": "année",
    "tt_premium": "prime, pb",
    "tt_rrp": "ON RRP, Md USD",
    "ch_premium": "Prime de fin de mois sur l'écart",
    "ch_rrp": "Recours à l'ON RRP",
    "cap2": (
        "Deux graphiques plutôt que deux axes sur un seul. La prime de fin de "
        "mois avoisine 9 à 13 pb en 2018 et 2019, elle est quasi nulle de 2020 "
        "à 2022, lorsque le recours à l'ON RRP approchait "
        f"2{NNBSP}000 milliards de dollars, et réapparaît à mesure que la "
        "facilité se vide. Dans un système saturé de liquidités, les "
        "contraintes de bilan de fin de mois n'avaient aucune prise."
    ),

    "s3": "Le modèle apporte-t-il quelque chose à un modèle autorégressif ?",
    "ax_r2": "R² hors échantillon face à l'AR(1)",
    "tt_r2": "R² face à l'AR(1)",
    "ch_r2": "Valeur positive : le LASSO bat l'AR(1)",
    "cap3": (
        "Zéro est une référence trop faible pour cette variable et n'est pas "
        "retenu. La médiane glissante retire le niveau de l'écart mais pas sa "
        "tendance lente, si bien que la déviation reste autocorrélée à 0,81 et "
        "qu'un modèle autorégressif seul atteint un R² de 0,64 face à zéro. Le "
        "sens des barres porte le signe, la couleur n'est donc pas le seul "
        "repère. Le modèle perd en 2020 et 2021, car la fenêtre glissante doit "
        "traverser la rupture de régime avant de s'adapter."
    ),
    "ch_fan": "Prévision, intervalle à 80 % et réalisation",
    "ax_dev": "déviation, pb",
    "fan_inside": "dans l'intervalle",
    "fan_outside": "hors intervalle",
    "tt_outcome": "réalisation, pb",
    "tt_forecast": "prévision, pb",
    "tt_band": "intervalle à 80 %, pb",
    "cap_fan": (
        "Les 250 derniers jours. La courbe est la prévision en deux étapes de la déviation du "
        "lendemain ; la bande va du 10e au 90e centile des 250 erreurs de "
        "prévision précédentes uniquement, sans jamais voir le jour qu'elle "
        "couvre. Depuis mai 2021, elle contient la réalisation {all} % des "
        "jours, {other} % hors fins de mois, mais seulement {me} % les fins "
        "de mois et {qe} % les fins de trimestre, où les erreurs dépassent ce "
        "que suggère l'ensemble des erreurs."
    ),
    "cap3_dm": (
        "Le gain est-il significatif ? Un test de Diebold-Mariano sur les "
        "erreurs quadratiques, avec variance HAC, le juge significatif depuis "
        "2024 (p = {p24}), mais pas sur l'ensemble de la période depuis mai "
        "2020 (p = {pall}) : les pertes de 2020 compensent les gains ultérieurs."
    ),

    "s3b": "Sur quoi le modèle s'appuie-t-il réellement ?",
    "kind_one": "un par un",
    "kind_group": "permutés en bloc",
    "ax_rmse": "hausse de la RMSE, pb",
    "tt_predictor": "prédicteur",
    "tt_rmse": "hausse de la RMSE, pb",
    "tt_p10": "10e centile, pb",
    "tt_p90": "90e centile, pb",
    "ch_importance": "Dégradation de la prévision après permutation",
    "groups": {
        "calendar, all five": "calendrier, les cinq",
        "month/quarter/year nest": "imbrication mois/trimestre/année",
        "dispersion pair": "paire de dispersion",
        "rate-change pair": "paire de variation de taux",
        "balance sheet, all four": "bilan, les quatre",
    },
    "cap3b": (
        "Permutation par blocs de 21 jours pour préserver la structure "
        "sérielle, répétée 30 fois ; les moustaches couvrent du 10e au 90e "
        "centile de ces répétitions. Les prédicteurs corrélés sont aussi "
        "permutés ensemble, car les indicatrices de calendrier sont "
        "imbriquées : toute fin de trimestre est une fin de mois et toute fin "
        "d'année une fin de trimestre, de sorte qu'un par un ils se "
        "compensent. Les quatre variables de bilan n'apportent rien, même "
        "conjointement, à −0,005 pb. Une valeur négative signifie que la "
        "permutation a amélioré la prévision par hasard, ce qui relève du "
        "bruit."
    ),

    "s4": "Cette capacité prédictive a-t-elle une valeur économique ? Non",
    "s4_intro": (
        "La trésorerie au jour le jour du lendemain est placée soit en repo au "
        "SOFR, soit auprès de la facilité au taux servi, sur décision prise la "
        "veille. Le portage se décompose exactement en "
        "`base + déviation + corridor`, et la base comme le corridor sont "
        "connus un jour à l'avance. La référence pertinente est donc une règle "
        "qui ne dispose que de la partie connue, et non le prêt systématique "
        "passif, qui attribuerait au modèle le mérite du corridor."
    ),
    "col_rule": "règle",
    "col_net": "pb nets",
    "col_vs_always": "écart au prêt systématique",
    "col_vs_known": "écart à la partie connue",
    "rule_always": "prêt systématique",
    "rule_known": "partie connue seule, sans modèle",
    "rule_ar1": "AR(1)",
    "rule_lasso": "LASSO en deux étapes",
    "rule_perfect": "prévision parfaite",
    "s5": "Ce que vaut la fourchette",
    "s5_cap": (
        "La ligne à 90 % lue comme le taux fixe maximal à accepter pour une fin "
        "de mois : le coussin est le surcoût d'un blocage à ce niveau, le "
        "dépassement la perte d'un renouvellement quand elle cède. Par fin de "
        "mois, en pb et en dollars pour 1 milliard."
    ),
    "m_value": "Ce que vaut la fourchette",
    "s5_intro": (
        "La ligne à 90 % se lit comme un seuil de rentabilité : le taux fixe le "
        "plus élevé qu'un emprunteur tenu de se financer sur la fin de mois "
        "devrait accepter. Le **coussin** est le surcoût d'un blocage au niveau "
        "de la ligne quand la fin de mois fixe en dessous ; le **dépassement** "
        "est la perte d'un renouvellement au jour le jour quand elle fixe au-"
        "dessus. Fins de mois hors échantillon depuis 2020, par fin de mois, en "
        "pb et en dollars pour 1 milliard (une fin de mois un vendredi porte "
        "trois nuits)."
    ),
    "s5_read": (
        "Aux fins de trimestre, la ligne du modèle a cédé {m_miss} fois sur {n} "
        "prévisions (au pire {m_worst} pb) ; la ligne naïve a cédé {v_miss} fois "
        "(au pire {v_worst} pb). Le prix de cette sécurité est le coussin : "
        "{m_cush} pb en moyenne contre {v_cush} pb."
    ),
    "s5_caveat": (
        "Ce n'est pas un compte de résultat : les données publiques ne "
        "contiennent aucune cotation de pension à terme, et le SOFR est un taux "
        "de référence, pas un taux négociable."
    ),
    "tv_qe": "Fins de trimestre",
    "tv_me": "Fins de mois",
    "tv_h": "h",
    "tv_method": "ligne",
    "tv_hits": "tenue",
    "tv_cush": "coussin pb",
    "tv_over": "dépass. pb",
    "tv_worst": "pire pb",
    "tv_cush_usd": "coussin $/Md",
    "tv_over_usd": "dépass. $/Md",
    "tv_model": "modèle",
    "tv_naive": "naïve",
    "conclusion": (
        "L'opportunité totale représente **{prize} pb** de rendement annualisé. "
        "Une règle sans modèle en capte les deux tiers, et l'avantage du LASSO "
        "sur un modèle autorégressif est de {edge} pb, c'est-à-dire rien. Avec "
        "un coût de bascule de 1 pb, le LASSO passe derrière l'AR(1), {lasso1} "
        "contre {ar1_1}. Les deux facilités de la Fed encadrent le corridor si "
        "étroitement que la décision de placement au jour le jour ne recèle "
        "presque aucune valeur. En 2022, le prêt systématique cédait 1,55 pb "
        "par rapport à la facilité et toutes les règles plus élaborées ne font "
        f"que revenir à zéro. C'est pourquoi près de 2{NNBSP}000 milliards de "
        "dollars étaient placés à l'ON RRP : non pour rechercher du portage, "
        "mais simplement parce que la facilité rémunérait davantage."
    ),
    "sources": (
        "Sources : SOFR, EFFR avec la fourchette cible du FOMC, et opérations "
        "ON RRP issues de l'API des marchés de la Federal Reserve Bank of New "
        "York. Treasury General Account (TGA) issu de l'API Fiscal Data du "
        "Trésor américain. Écarts des taux administrés tirés des notes de mise "
        "en œuvre de la Réserve fédérale. Réalisé avec pandas et scikit-learn ; "
        "aucune donnée payante. Les limites et les extensions écartées "
        "figurent dans docs/research-notes.md, dans le dépôt."
    ),
}

# Tabs, the answer-first header, the track record tab and the confidence test
# (added December 2026). Kept in one block per language so the pair is easy
# to compare.
EN.update({
    "tab_forecast": "Forecast",
    "tab_track": "Track record",
    "tab_research": "Research",
    "hero_print_label": "Next print · {date}",
    "hero_print_cap": "{dev} bp vs 60-day median · 80% range {lo}–{hi}%",
    "conf_high": "high",
    "conf_medium": "medium",
    "conf_low": "low",
    "hero_turn_label": "Next turn · {kind} · {date} · {days} days",
    "hero_turn_cap": (
        "90% line: SOFR at or below it on {cov}% of past {kinds} at this "
        "horizon. Median {q50} bp vs top of range."
    ),
    "hero_ye_value": "history only",
    "hero_ye_cap": (
        "No model for year-ends. Past {n} printed {pmin} to {pmax} bp over their "
        "60-day median, the last three {last3}. On today's median ({base} bp) "
        "the last three would give {lo3} to {hi3} bp vs top of range."
    ),
    "hero_rec_label": "Live record since {start}",
    "hero_rec_value": "{k}/{n} in range",
    "hero_rec_cap": "Target 80%. 95% interval for the true rate: {lo}–{hi}%.",
    "hero_rec_none": "no day scored yet",
    "hero_rec_mae": "Mean error {e} bp against {nv} bp for naive, over {m} days. Bias {b} bp (printed minus forecast).",
    "cards_aria": "Last turn and the next ones",
    "card_printed": "printed {v} bp",
    "card_held": "at or below the last 90% line issued by 10:00 a.m. ET ({q} bp)",
    "card_broke": "above the last 90% line issued by 10:00 a.m. ET ({q} bp)",
    "card_noline": "no 90% line archived",
    "card_awaiting": "awaiting print",
    "card_line": "90% line {v} bp · SOFR {s}%",
    "card_hist": "history only: past median {v} bp",
    "card_days": "in {d} days",
    "trk_period": "Period",
    "trk_p7": "Last 7 days",
    "trk_p30": "Last 30 days",
    "trk_all": "Since going live",
    "trk_k_hit": "Inside the 80% range",
    "trk_k_hit_cap": "95% interval {lo}–{hi}%",
    "trk_k_mae": "Mean error, bp",
    "trk_k_time": "Issued before the print",
    "dt_title": "When is the model wrong?",
    "dt_intro": (
        "One-day forecasts from the walk-forward backtest, grouped by the kind of "
        "target day. Mean absolute error in bp of the deviation; bias is printed "
        "minus forecast, so a positive bias means prints came in above it."
    ),
    "dt_all": "Since May 2020",
    "dt_2024": "Since 2024",
    "dt_period": "Period",
    "dt_type": "day",
    "dt_n": "days",
    "dt_model": "model",
    "dt_ar1": "AR(1)",
    "dt_naive": "naive",
    "dt_bias": "model bias",
    "dt_turn": "month-end turn",
    "dt_pre_turn": "1 to 3 days before a turn",
    "dt_month_start": "month start",
    "dt_mid_settle": "mid-month settlement",
    "dt_other": "other days",
    "trk_cap": (
        "One row per target day, the last run for it. Naive: the last known "
        "deviation carried forward."
    ),
    "tr_issued": "issued (New York)",
    "tr_ar1": "AR(1), bp",
    "evo_title": "How the forecast for one turn moved",
    "evo_pick": "Turn",
    "evo_cap": (
        "What the app published on each run, from about 20 settlement days "
        "out to the day before. Dashed: the print once known. Runs before 13 "
        "November 2026 have the path but no turn quantiles."
    ),
    "evo_x": "settlement days before the turn",
    "evo_path": "path, two-stage",
    "evo_q50": "median, turn model",
    "evo_q90": "90% line",
    "evo_print": "print",
    "evo_none": "No archived path covers a turn yet.",
    "evo_pending": "upcoming",
    "hz_title": "Live record by horizon",
    "hz_cap": (
        "Every archived run scored against the print, as the backtest scores it: "
        "the deviation from the 60-day median stored with the forecast. SOFR error: "
        "the implied SOFR shown against published SOFR, which also counts Fed moves "
        "the path could not know. One target day appears at several horizons, so rows "
        "overlap and are not independent. Target coverage 80%. Runs up to 22 Dec 2026 "
        "kept the month-start and mid-month effects on too long beyond 1 day ahead, "
        "which flatters them: recalculated, the gains to that date are +20, +26 and "
        "+25%, not +28, +37 and +40%."
    ),
    "hz_h": "days ahead",
    "hz_mae": "mean error, bp",
    "hz_naive": "naive, bp",
    "hz_gain": "gain vs naive",
    "hz_cov": "in 80% range",
    "hz_q90": "turns at or below 90% line",
    "hz_none": "Nothing scored yet.",
    "dl_live": "Next-day record",
    "dl_horizon": "Live record by horizon",
    "dl_evolution": "Turn forecast history",
    "dl_conf": "Confidence backtest",
    "s6": "Can the model flag a hard day? Yes on ordinary days, not on turns",
    "s6_cap": (
        "Spread between three forecasts of the same day (naive, AR(1), LASSO), "
        "cut into thirds over the previous 250 days. Out of sample."
    ),
    "c_level": "confidence",
    "c_mae": "mean error, bp",
    "c_cov80": "in 80% interval",
    "c_spread": "mean spread, bp",
    "s6_read": (
        "Rank correlation of spread and error: {r_all} on all days, {r_24} "
        "since 2024. Since 2024 every turn day is low, so the label is not "
        "shown on the other pages. A per-level interval covered {ccov}% "
        "against {cur}%."
    ),
    "m_conf": "Confidence level",
    "s6_intro": (
        "Every day three forecasts of the deviation exist before the target "
        "day: yesterday's value carried forward, AR(1) and the two-stage "
        "LASSO. Their standard deviation is the spread. Each day is placed in "
        "a third of the spreads of the 250 days before it: high, medium or low "
        "confidence. The cut points roll rather than expand, because spreads "
        "have been larger since 2024. The spread ranks errors well (Spearman "
        "about 0.67 over all days, 0.48 since 2024); the five stage-two models "
        "of the rival table disagree less usefully (about 0.36). On turn days "
        "since 2024 every day falls in the low level, so there the label adds "
        "nothing to the calendar, and turns are what this app is for. So the "
        "label stays a documented result here and is not shown on the "
        "Forecast or Track record pages. A level-specific interval was also "
        "tested: narrower, but it covered less than the target and scored no "
        "better, so the interval is unchanged."
    ),
    "nav_confidence": "Confidence",
    "miss_title": "Largest misses in the period",
    "miss_err": "error, bp",
    "hard_title": "Hardest turns in the backtest, one day ahead",
    "hard_line": "90% line, bp",
    "hard_over": "print minus line, bp",
    "hard_cap": (
        "{n} out-of-sample turns from 2020, ranked by how far the print came "
        "above the calibrated 90% line made from data up to the day before. {k} broke it."
    ),
    "dl_misses": "Largest live misses",
    "dl_daytype": "Backtest errors by day type",
    "dl_hard": "Hardest backtest turns",
    "fwd_ye_tt": "year-end, history only: today's 60-day median plus the last three year-end premiums, median (lowest / highest)",
})

FR.update({
    "tab_forecast": "Prévision",
    "tab_track": "Suivi",
    "tab_research": "Analyse",
    "hero_print_label": "Prochaine publication · {date}",
    "hero_print_cap": "{dev} pb vs médiane 60 jours · fourchette 80 % {lo}–{hi} %",
    "conf_high": "élevée",
    "conf_medium": "moyenne",
    "conf_low": "faible",
    "hero_turn_label": "Prochaine échéance · {kind} · {date} · {days} jours",
    "hero_turn_cap": (
        "Ligne à 90 % : SOFR en dessous sur {cov} % des {kinds} passées à cet "
        "horizon. Médiane {q50} pb vs haut de fourchette."
    ),
    "hero_ye_value": "historique seulement",
    "hero_ye_cap": (
        "Pas de modèle pour les fins d'année. Les {n} passées se sont fixées "
        "de {pmin} à {pmax} pb au-dessus de leur médiane sur 60 jours, les trois "
        "dernières à {last3}. Sur la médiane du jour ({base} pb), ces trois "
        "dernières donneraient {lo3} à {hi3} pb vs haut de fourchette."
    ),
    "hero_rec_label": "Suivi en direct depuis le {start}",
    "hero_rec_value": "{k}/{n} dans la fourchette",
    "hero_rec_cap": "Cible 80 %. Intervalle à 95 % du vrai taux : {lo}–{hi} %.",
    "hero_rec_none": "aucun jour évalué",
    "hero_rec_mae": "Erreur moyenne {e}\u00a0pb contre {nv}\u00a0pb pour le naïf, sur {m}\u00a0jours. Biais {b}\u00a0pb (publié moins prévu).",
    "cards_aria": "Dernière échéance et les suivantes",
    "card_printed": "publié {v} pb",
    "card_held": "sous la dernière ligne à 90 % émise avant 10 h New York ({q} pb)",
    "card_broke": "au-dessus de la dernière ligne à 90 % émise avant 10 h New York ({q} pb)",
    "card_noline": "pas de ligne à 90 % archivée",
    "card_awaiting": "en attente",
    "card_line": "ligne à 90 % {v} pb · SOFR {s} %",
    "card_hist": "historique : médiane {v} pb",
    "card_days": "dans {d} jours",
    "trk_period": "Période",
    "trk_p7": "7 derniers jours",
    "trk_p30": "30 derniers jours",
    "trk_all": "Depuis le lancement",
    "trk_k_hit": "Dans la fourchette à 80 %",
    "trk_k_hit_cap": "intervalle à 95 % {lo}–{hi} %",
    "trk_k_mae": "Erreur moyenne, pb",
    "trk_k_time": "Émise avant publication",
    "dt_title": "Quand le modèle se trompe-t-il ?",
    "dt_intro": (
        "Prévisions à un jour du backtest glissant, groupées par type de jour "
        "cible. Erreur absolue moyenne en pb de l'écart ; le biais est publié "
        "moins prévu, donc un biais positif signifie des fixings au-dessus."
    ),
    "dt_all": "Depuis mai 2020",
    "dt_2024": "Depuis 2024",
    "dt_period": "Période",
    "dt_type": "jour",
    "dt_n": "jours",
    "dt_model": "modèle",
    "dt_ar1": "AR(1)",
    "dt_naive": "naïf",
    "dt_bias": "biais du modèle",
    "dt_turn": "fin de mois",
    "dt_pre_turn": "1 à 3 jours avant une fin de mois",
    "dt_month_start": "début de mois",
    "dt_mid_settle": "règlement de mi-mois",
    "dt_other": "autres jours",
    "trk_cap": (
        "Une ligne par jour cible, le dernier passage pour ce jour. Naïf : le "
        "dernier écart connu reconduit."
    ),
    "tr_issued": "émise (New York)",
    "tr_ar1": "AR(1), pb",
    "evo_title": "Comment la prévision d'une échéance a évolué",
    "evo_pick": "Échéance",
    "evo_cap": (
        "Ce que l'application a publié à chaque passage, d'environ 20 jours "
        "ouvrés avant jusqu'à la veille. En pointillé : la publication une fois "
        "connue. Les passages avant le 13 novembre 2026 ont le chemin sans les "
        "quantiles d'échéance."
    ),
    "evo_x": "jours ouvrés avant l'échéance",
    "evo_path": "chemin, deux étapes",
    "evo_q50": "médiane, modèle d'échéance",
    "evo_q90": "ligne à 90 %",
    "evo_print": "publication",
    "evo_none": "Aucun chemin archivé ne couvre encore une échéance.",
    "evo_pending": "à venir",
    "hz_title": "Suivi en direct par horizon",
    "hz_cap": (
        "Chaque passage archivé est comparé à la publication, comme dans le backtest : "
        "l'écart à la médiane sur 60 jours enregistrée avec la prévision. Erreur SOFR : "
        "le SOFR implicite affiché face au SOFR publié, qui compte aussi les décisions "
        "de la Fed que le chemin ne pouvait pas connaître. Un même jour cible apparaît à "
        "plusieurs horizons : les lignes se recouvrent et ne sont pas indépendantes. "
        "Couverture cible 80 %. Les passages jusqu'au 22 déc. 2026 gardaient trop "
        "longtemps les effets de début et de milieu de mois au-delà de 1 jour, ce qui "
        "les flatte : recalculés, les gains à cette date sont de +20, +26 et +25 %, "
        "et non +28, +37 et +40 %."
    ),
    "hz_h": "jours d'avance",
    "hz_mae": "erreur moyenne, pb",
    "hz_naive": "naïf, pb",
    "hz_gain": "gain vs naïf",
    "hz_cov": "dans la fourchette à 80 %",
    "hz_q90": "échéances sous la ligne à 90 %",
    "hz_none": "Rien d'évalué pour l'instant.",
    "dl_live": "Suivi du lendemain",
    "dl_horizon": "Suivi par horizon",
    "dl_evolution": "Historique des prévisions d'échéance",
    "dl_conf": "Test de confiance",
    "s6": "Le modèle repère-t-il un jour difficile ? Oui les jours ordinaires, pas aux échéances",
    "s6_cap": (
        "Écart entre trois prévisions du même jour (naïf, AR(1), LASSO), "
        "découpé en tiers sur les 250 jours précédents. Hors échantillon."
    ),
    "c_level": "confiance",
    "c_mae": "erreur moyenne, pb",
    "c_cov80": "dans l'intervalle à 80 %",
    "c_spread": "écart moyen, pb",
    "s6_read": (
        "Corrélation de rang entre écart et erreur : {r_all} sur tous les "
        "jours, {r_24} depuis 2024. Depuis 2024, chaque échéance est au niveau "
        "faible : le niveau n'apparaît donc pas sur les autres pages. Un "
        "intervalle par niveau a couvert {ccov} % contre {cur} %."
    ),
    "m_conf": "Niveau de confiance",
    "s6_intro": (
        "Chaque jour, trois prévisions de l'écart existent avant le jour "
        "cible : la valeur de la veille reconduite, l'AR(1) et le LASSO en deux "
        "étapes. Leur écart-type est la dispersion. Chaque jour est placé dans "
        "un tiers des dispersions des 250 jours précédents : confiance élevée, "
        "moyenne ou faible. Les seuils sont glissants et non cumulés, car les "
        "dispersions sont plus fortes depuis 2024. La dispersion classe bien "
        "les erreurs (Spearman d'environ 0,67 sur tous les jours, 0,48 depuis "
        "2024) ; les cinq modèles concurrents de deuxième étape sont moins "
        "utiles (environ 0,36). Sur les échéances depuis 2024, tous les jours "
        "tombent au niveau faible : là, le niveau n'ajoute rien au calendrier, "
        "et les échéances sont l'objet de cette application. Le niveau reste "
        "donc un résultat documenté ici et n'apparaît ni sur la page Prévision "
        "ni sur la page Suivi. Un intervalle propre à chaque niveau a aussi été "
        "testé : plus étroit, mais sous la couverture cible et pas meilleur au "
        "score, donc l'intervalle ne change pas."
    ),
    "nav_confidence": "Confiance",
    "miss_title": "Plus grosses erreurs de la période",
    "miss_err": "erreur, pb",
    "hard_title": "Échéances les plus difficiles du backtest, à un jour",
    "hard_line": "ligne à 90 %, pb",
    "hard_over": "publication moins ligne, pb",
    "hard_cap": (
        "{n} échéances hors échantillon depuis 2020, classées selon l'écart "
        "entre la publication et la ligne à 90 % calibrée de la veille. {k} "
        "l'ont dépassée."
    ),
    "dl_misses": "Plus grosses erreurs en direct",
    "dl_daytype": "Erreurs du backtest par type de jour",
    "dl_hard": "Échéances les plus difficiles",
    "fwd_ye_tt": "fin d'année, historique seulement : médiane 60 jours du jour plus les primes des trois dernières fins d'année, médiane (min / max)",
})


# Run status, forward-calendar toolbar, legend chips and table, D+n badges,
# footer disclaimer.
EN.update({
    "gain_days": "over {m} scored days · bias {b} bp, printed minus forecast",
    "status_title": "Run status · {k}/{n}",
    "status_rates": "Rates received",
    "status_rates_d": "SOFR and EFFR to {date}",
    "status_bal": "Balances received",
    "status_bal_d": "ON RRP to {rrp} · TGA to {tga}",
    "status_issued": "Forecast issued",
    "status_issued_d": "{run} for {target}",
    "status_issued_none": "no live forecast yet",
    "status_scored": "Last call scored",
    "status_scored_d": "{date}: printed {p} bp, forecast {f} bp",
    "status_scored_none": "awaiting the first print",
    "fwd_run": "Run",
    "fwd_run_latest": "Latest · as of {date}",
    "fwd_run_past": "As of {date}",
    "fwd_ranges": "Turn ranges (p50–p95)",
    "fwd_printed": "printed",
    "fwd_ye_leg": "year-end: history",
    "fwd_top_leg": "top of range",
    "fwd_c_day": "Day",
    "fwd_c_date": "Date",
    "fwd_c_type": "Type",
    "fwd_c_fc": "Forecast, bp",
    "fwd_c_q90": "90% line, bp",
    "fwd_c_sofr": "SOFR, %",
    "fwd_c_real": "Printed, bp",
    "fwd_c_err": "Error, bp",
    "fwd_tbl_cap": ("bp vs top of the target range. Turn days show the calibrated median and 90% "
                    "line, ordinary days the AR path. Error is printed minus forecast. "
                    "Mean absolute error over {m} printed days: {e} bp."),
    "fwd_tbl_cap_none": ("bp vs top of the target range. Turn days show the calibrated median and "
                         "90% line, ordinary days the AR path. Pick an earlier run to see it scored."),
    "day_badge": "D+{d}",
    "disclaimer": ("Student project, emlyon business school. These forecasts are not "
                   "investment advice."),
})

FR.update({
    "gain_days": "sur {m} jours notés · biais {b} pb, publié moins prévu",
    "status_title": "État de la mise à jour · {k}/{n}",
    "status_rates": "Taux reçus",
    "status_rates_d": "SOFR et EFFR au {date}",
    "status_bal": "Soldes reçus",
    "status_bal_d": "ON RRP au {rrp} · TGA au {tga}",
    "status_issued": "Prévision émise",
    "status_issued_d": "{run} pour le {target}",
    "status_issued_none": "pas encore de prévision en direct",
    "status_scored": "Dernière prévision notée",
    "status_scored_d": "{date} : publié {p} pb, prévu {f} pb",
    "status_scored_none": "en attente de la première publication",
    "fwd_run": "Exécution",
    "fwd_run_latest": "Dernière · au {date}",
    "fwd_run_past": "Au {date}",
    "fwd_ranges": "Fourchettes des échéances (p50–p95)",
    "fwd_printed": "publié",
    "fwd_ye_leg": "fin d'année : historique",
    "fwd_top_leg": "haut de la fourchette",
    "fwd_c_day": "Jour",
    "fwd_c_date": "Date",
    "fwd_c_type": "Type",
    "fwd_c_fc": "Prévu, pb",
    "fwd_c_q90": "Ligne à 90 %, pb",
    "fwd_c_sofr": "SOFR, %",
    "fwd_c_real": "Publié, pb",
    "fwd_c_err": "Erreur, pb",
    "fwd_tbl_cap": ("pb vs haut de la fourchette cible. Les échéances montrent la médiane et la "
                    "ligne à 90 % calibrées, les jours ordinaires la trajectoire AR. Erreur = "
                    "publié moins prévu. Erreur absolue moyenne sur {m} jours publiés : {e} pb."),
    "fwd_tbl_cap_none": ("pb vs haut de la fourchette cible. Les échéances montrent la médiane et "
                         "la ligne à 90 % calibrées, les jours ordinaires la trajectoire AR. "
                         "Choisissez une exécution passée pour la voir notée."),
    "day_badge": "J+{d}",
    "disclaimer": ("Projet étudiant, emlyon business school. Ces prévisions ne constituent pas "
                   "un conseil d'investissement."),
})


def _fr_typography(s: str) -> str:
    s = re.sub(r" ([:;?!%])", NNBSP + r"\1", s)
    return re.sub(r"(\d) (pb\b)", r"\1" + NBSP + r"\2", s)


def _apply(v, f):
    if isinstance(v, str):
        return f(v)
    if isinstance(v, dict):
        return {k: _apply(x, f) for k, x in v.items()}
    return v


# Declutter pass (16 Dec 2026): each page answers one question; the rest
# moved to Research.
EN.update({
    "hero_rec_line": "{k}/{n} inside the 80% range since {start} · [Track record](./track)",
    "status_warn": "Run check failed: {steps}. The numbers below may be a day old.",
    "show_tables": "Show tables",
    "ye_hist_title": "Past year-ends: history, not a forecast",
    "desk_notes_title": "Desk notes: morning note and client note",
})
FR.update({
    "hero_rec_line": "{k}/{n} dans la fourchette à 80 % depuis le {start} · [Suivi](./track)",
    "status_warn": "Contrôle de la mise à jour en échec : {steps}. Les chiffres ci-dessous peuvent dater d'un jour.",
    "show_tables": "Voir les tableaux",
    "ye_hist_title": "Fins d'année passées : historique, pas une prévision",
    "desk_notes_title": "Notes du desk : note du matin et note client",
})


# Peer review of 16 Dec 2026: two live scorecards (published SOFR first, the
# model's own target second), forecast timing against a desk cutoff, and the
# research benchmark against a calendar-only historical premium.
EN.update({
    "hero_rec_line": "{k}/{n} SOFR prints inside the shown 80% range since {start} · [Track record](./track)",
    "trk_k_hit": "Published SOFR inside the shown 80% range",
    "trk_dev_hits": "model target (deviation): {k}/{n}",
    "trk_unconf_miss": "{k} miss on an unconfirmed Fed range",
    "trk_k_mae": "Mean error of the SOFR shown, bp",
    "trk_k_mae_cap2": "naive (last SOFR) {nv} · model target {dm} vs naive {dn}",
    "trk_k_time": "Issued before the print",
    "trk_k_time_cap2": ("first run per day · ready by 10:00 a.m. New York on the day: {k}/{n} · "
                        "first run after the day ended: {late}"),
    "trk_missing": "no forecast for {days}",
    "trk_k_ready": "Ready by 10:00 a.m. New York",
    "trk_k_ready_cap": ("first run per target day, against the morning funding decision · "
                        "issued before the SOFR print: {k}/{n} · first run after the day ended: {late}"),
    "hz_sofr": "SOFR error, bp",
    "hz_sofr_naive": "last SOFR, bp",
    "tr_sofr_range": "SOFR range shown, %",
    "tr_sofr_real": "SOFR printed, %",
    "tr_hit_level": "SOFR inside",
    "tr_hit": "deviation inside",
    "trk_cap": (
        "One row per target day, last run. Headline: the SOFR range shown vs published SOFR. "
        "Deviation: the model's own target, scored with the realised Fed range, so the 10 Dec "
        "2026 hike missed in SOFR only. Naive: last value carried forward."
    ),
    "dl_bench": "Turn benchmarks",
    "client_line1_far": ("{Kind} is in {days} settlement days ({date}), beyond the 15 days the "
                         "turn model is tested on, so no model line is given yet."),
    "hero_print_passed": "Published {when} (New York); awaiting the next run.",
    "outside_tested": "Outside tested horizon",
    "outside_tested_cap": "The turn model is tested up to {max} settlement days ahead. A line appears once the turn is that close.",
    "calc_untested": ("The window holds a turn more than {max} settlement days away ({dates}). The turn "
                      "model is not tested that far out, so no price is given."),
    "nav_benchmark": "Benchmarks",
    "bm_title": "Which turn forecast is worth using?",
    "bm_lead": (
        "The 90% line on {nme} month-ends and {nqe} quarter-ends since {start}, walk-forward: "
        "the model against a naive range and a calendar-only historical premium (60-day "
        "median plus the premium of past turns of the same type). Lower pinball loss is better."
    ),
    "bm_type": "turn",
    "bm_h": "days ahead",
    "bm_model": "model",
    "bm_naive": "naive range",
    "bm_prem": "historical premium",
    "bm_best": "lowest loss",
    "bm_cell": "{p} ({k}/{n})",
    "bm_cap": (
        "Pinball loss in bp (turns at or below the line). The model beats the premium at "
        "every horizon, clearly (95% bootstrap) on month-ends at 1, 10 and 15 days and on "
        "1-day quarter-ends. Against naive no gap is clear; naive wins month-ends at 1, 5 "
        "and 10 days."
    ),
})
FR.update({
    "hero_rec_line": "{k}/{n} SOFR publiés dans la fourchette à 80 % affichée depuis le {start} · [Suivi](./track)",
    "trk_k_hit": "SOFR publié dans la fourchette à 80 % affichée",
    "trk_dev_hits": "cible du modèle (écart) : {k}/{n}",
    "trk_unconf_miss": "{k} raté sur une fourchette Fed non confirmée",
    "trk_k_mae": "Erreur moyenne du SOFR affiché, pb",
    "trk_k_mae_cap2": "naïf (dernier SOFR) {nv} · cible du modèle {dm} vs naïf {dn}",
    "trk_k_time": "Émise avant publication",
    "trk_k_time_cap2": ("premier calcul par jour · prête à 10 h New York le jour même : {k}/{n} · "
                        "premier calcul après la fin du jour : {late}"),
    "trk_missing": "aucune prévision pour {days}",
    "trk_k_ready": "Prête à 10 h New York",
    "trk_k_ready_cap": ("premier calcul par jour cible, face à la décision de financement du matin · "
                        "émise avant la publication du SOFR : {k}/{n} · premier calcul après la fin du jour : {late}"),
    "hz_sofr": "erreur SOFR, pb",
    "hz_sofr_naive": "dernier SOFR, pb",
    "tr_sofr_range": "fourchette SOFR affichée, %",
    "tr_sofr_real": "SOFR publié, %",
    "tr_hit_level": "SOFR dedans",
    "tr_hit": "écart dedans",
    "trk_cap": (
        "Une ligne par jour cible, dernier calcul. En tête : la fourchette SOFR affichée face au "
        "SOFR publié. Écart : la cible du modèle, notée avec la fourchette Fed réalisée, d'où "
        "le 10 déc. 2026 raté en SOFR seulement. Naïf : dernière valeur reconduite."
    ),
    "dl_bench": "Comparaison des prévisions d'échéance",
    "client_line1_far": ("{Kind} tombe dans {days} jours de règlement ({date}), au-delà des 15 "
                         "jours sur lesquels le modèle est testé : pas encore de ligne du modèle."),
    "hero_print_passed": "Publié le {when} (New York) ; en attente du prochain calcul.",
    "outside_tested": "Hors de l'horizon testé",
    "outside_tested_cap": "Le modèle d'échéance est testé jusqu'à {max} jours de règlement. La ligne apparaît quand l'échéance est assez proche.",
    "calc_untested": ("La période contient une échéance à plus de {max} jours de règlement ({dates}). Le "
                      "modèle n'est pas testé si loin, donc aucun prix n'est donné."),
    "nav_benchmark": "Comparaisons",
    "bm_title": "Quelle prévision d'échéance vaut la peine ?",
    "bm_lead": (
        "La ligne à 90 % sur {nme} fins de mois et {nqe} fins de trimestre depuis le {start}, "
        "en walk-forward : le modèle face à une fourchette naïve et à une prime historique "
        "calendaire (médiane 60 jours plus la prime passée du même type)."
    ),
    "bm_type": "échéance",
    "bm_h": "jours avant",
    "bm_model": "modèle",
    "bm_naive": "fourchette naïve",
    "bm_prem": "prime historique",
    "bm_best": "perte la plus basse",
    "bm_cell": "{p} ({k}/{n})",
    "bm_cap": (
        "Perte pinball en pb (échéances sous la ligne). Le modèle bat la prime à chaque "
        "horizon, nettement (bootstrap 95 %) sur les fins de mois à 1, 10 et 15 jours et à "
        "1 jour en trimestre. Face au naïf, pas d'écart net ; le naïf gagne les fins de mois "
        "à 1, 5 et 10 jours."
    ),
})


# Third pass after the reference site (21 Dec 2026): Track record chart and
# benchmark table, later turns line.
EN.update({
    "later_turns": "Later turns, beyond the {max}-day tested horizon:",
    "lc_title": "SOFR forecast against the print",
    "lc_y": "SOFR, %",
    "lc_print": "published SOFR",
    "lc_model": "our forecast",
    "lc_band": "80% range",
    "lc_lo": "80% range, low",
    "lc_hi": "80% range, high",
    "lc_err": "print minus forecast, bp",
    "lb_name": "forecast",
    "lb_model": "our model",
    "lb_naive": "naive (last SOFR)",
    "lb_mae": "mean error, bp",
    "lb_bias": "bias, bp",
    "lb_worst": "worst miss, bp",
    "lb_best": "closest on",
    "lb_gain": "less error than naive",
    "lb_cap": ("Same {n} days for all three, scored on published SOFR. Bias is print minus "
               "forecast: positive means the forecast was too low. Closest on: share of days "
               "each was nearest the print, ties split."),
    "trk_log": "Every day, one row per target ({n} days)",
})
FR.update({
    "later_turns": "Échéances suivantes, au-delà de l'horizon testé de {max} jours :",
    "lc_title": "SOFR prévu face au SOFR publié",
    "lc_y": "SOFR, %",
    "lc_print": "SOFR publié",
    "lc_model": "notre prévision",
    "lc_band": "fourchette à 80 %",
    "lc_lo": "fourchette à 80 %, bas",
    "lc_hi": "fourchette à 80 %, haut",
    "lc_err": "publié moins prévu, pb",
    "lb_name": "prévision",
    "lb_model": "notre modèle",
    "lb_naive": "naïf (dernier SOFR)",
    "lb_mae": "erreur moyenne, pb",
    "lb_bias": "biais, pb",
    "lb_worst": "pire écart, pb",
    "lb_best": "le plus proche",
    "lb_gain": "erreur en moins face au naïf",
    "lb_cap": ("Les mêmes {n} jours pour les trois, notés sur le SOFR publié. Biais : publié "
               "moins prévu, positif si la prévision était trop basse. Le plus proche : part "
               "des jours où chacun était le plus près du SOFR publié, égalités partagées."),
    "trk_log": "Chaque jour, une ligne par cible ({n} jours)",
})
EN.update({
    "purpose": ("For a repo trader: where SOFR prints next, and how high it can spike at the "
                "next month-end. Three models forecast the same rate; the table shows which "
                "did best."),
    "sub_forecast": "Forecast",
    "sub_perf": "Performance",
    "ans_range": "80% range {lo}–{hi}%",
    "ans_passed": "Published already; scored at the next run.",
    "ans_turn_label": "Next turn · {kind} · {date} · {days} days",
    "ans_turn_cap": "90% line: SOFR stayed under it on {cov}% of past turns.",
    "ans_ye": "No model for year-ends: range from the last three, on today's level.",
    "race_title": "SOFR forecast by each model against the print",
    "race_pick": "Models",
    "race_series": "series",
    "race_today": "last print",
    "race_cap": ("Last 20 days scored, then tomorrow and our model's path ahead (dashed). "
                 "Turn days are on the forward calendar below."),
    "best_title": "Which model did best",
    "best_chip": "best",
})
FR.update({
    "purpose": ("Pour un trader repo : où le SOFR sera publié demain, et jusqu'où il peut monter "
                "à la prochaine fin de mois. Trois modèles prévoient le même taux ; le tableau "
                "montre lequel a fait le mieux."),
    "sub_forecast": "Prévision",
    "sub_perf": "Performance",
    "ans_range": "fourchette à 80 % {lo}–{hi} %",
    "ans_passed": "Déjà publié ; noté au prochain calcul.",
    "ans_turn_label": "Prochaine échéance · {kind} · {date} · {days} jours",
    "ans_turn_cap": "Ligne à 90 % : le SOFR est resté dessous sur {cov} % des échéances passées.",
    "ans_ye": "Pas de modèle pour les fins d'année : fourchette des trois dernières, au niveau du jour.",
    "race_title": "SOFR prévu par chaque modèle face au SOFR publié",
    "race_pick": "Modèles",
    "race_series": "série",
    "race_today": "dernière publication",
    "race_cap": ("Les 20 derniers jours notés, puis demain et le chemin de notre modèle "
                 "(pointillés). Les fins de mois sont sur le calendrier plus bas."),
    "best_title": "Quel modèle a fait le mieux",
    "best_chip": "meilleur",
})
# Labels from the independent review (21 Dec 2026).
EN.update({
    "trk_k_mae": "Mean absolute error of the SOFR shown, bp",
    "hz_mae": "mean absolute error, bp",
    "lb_mae": "mean absolute error, bp",
    "calc_quote": "Term repo quote, % (default is an illustration: today's level)",
    "calc_p90": "All-days-high scenario",
    "calc_be_p90": "All-days-high minus quote",
    "calc_note_short": (
        "{n} calendar days, {k} settlement days, {t} turns; act/360. The all-days-high "
        "scenario puts every day at its own 90th percentile at once: a stress case, not "
        "the 90th percentile of the total cost."
    ),
    "calc_priced": "Priced: {p} of {n} calendar days. The year-end's {d} days are left out.",
    "strip_rrp": "ON RRP usage, $bn",
    "strip_tga": "TGA, $bn",
    "strip_srf_take": "SRF take-up, $bn",
    "strip_bn": "$bn vs prior day",
    "card_days": "in {d} settlement days",
    "ans_turn_label": "Next turn · {kind} · {date} · in {days} settlement days",
    "later_turns": "Later turns, beyond the {max} settlement days the turn model is tested on:",
    "hero_ye_cap": (
        "No model for year-ends. The last {n3} year-ends printed {last3} bp over their own "
        "60-day median. Added to today's level, that gives {lo}–{hi}% SOFR. All {n} past "
        "year-ends on the same basis: {allo}–{alhi}%."
    ),
    "ans_stale_label": "Next print · no current forecast",
    "ans_stale_value": "Awaiting run",
    "ans_stale_cap": ("The last forecast was for {date}. That SOFR is out ({when}, New York), so "
                      "the forecast is no longer current. It is scored at the next run, due {due}."),
    "ans_last": "Last forecast, for {date}",
})
FR.update({
    "trk_k_mae": "Erreur absolue moyenne du SOFR affiché, pb",
    "hz_mae": "erreur absolue moyenne, pb",
    "lb_mae": "erreur absolue moyenne, pb",
    "calc_quote": "Cotation de pension à terme, % (valeur par défaut indicative : niveau du jour)",
    "calc_p90": "Scénario tous les jours hauts",
    "calc_be_p90": "Tous les jours hauts moins la cotation",
    "calc_note_short": (
        "{n} jours calendaires, {k} jours de règlement, {t} échéances ; exact/360. Le scénario "
        "tous les jours hauts place chaque jour à son 90e centile en même temps : un stress, "
        "pas le 90e centile du coût total."
    ),
    "calc_priced": "Prix calculé sur {p} des {n} jours calendaires. Les {d} jours de la fin d'année sont exclus.",
    "strip_rrp": "Recours ON RRP, Md$",
    "strip_tga": "TGA, Md$",
    "strip_srf_take": "Recours SRF, Md$",
    "strip_bn": "Md$ vs veille",
    "card_days": "dans {d} jours de règlement",
    "ans_turn_label": "Prochaine échéance · {kind} · {date} · dans {days} jours de règlement",
    "later_turns": "Échéances suivantes, au-delà des {max} jours de règlement testés :",
    "hero_ye_cap": (
        "Pas de modèle pour les fins d'année. Les {n3} dernières ont été publiées à {last3} pb "
        "au-dessus de leur médiane 60 jours. Ajouté au niveau du jour : SOFR {lo}–{hi} %. Les "
        "{n} fins d'année passées sur la même base : {allo}–{alhi} %."
    ),
    "ans_stale_label": "Prochaine publication · pas de prévision en cours",
    "ans_stale_value": "Calcul attendu",
    "ans_stale_cap": ("La dernière prévision portait sur le {date}. Ce SOFR est publié ({when}, "
                      "New York) : la prévision n'est plus d'actualité. Elle sera notée au "
                      "prochain calcul, prévu le {due}."),
    "ans_last": "Dernière prévision, pour le {date}",
})
EN.update({"race_turn": "next turn range",
           "race_cap2": ("Last 20 scored days, then tomorrow and our model's path ahead (dashed). "
                         "Red bar: the next turn's range (median to 90% line; for a year-end, the "
                         "last three year-ends on today's level).")})
FR.update({"race_turn": "fourchette de la prochaine échéance",
           "race_cap2": ("Les 20 derniers jours notés, puis demain et le chemin de notre modèle "
                         "(pointillés). Barre rouge : fourchette de la prochaine échéance (médiane "
                         "à ligne à 90 % ; pour une fin d'année, les trois dernières au niveau du jour).")})
EN.update({"ans_turn_label2": "Next turn · {kind} · {date}"})
FR.update({"ans_turn_label2": "Prochaine échéance · {kind} · {date}"})
EN.update({"calc_ye_be2": "With the year-end's {d} days included, the quote breaks even if SOFR prints at {lvl}% over the year-end."})
FR.update({"calc_ye_be2": "En incluant les {d} jours de fin d'année, la cotation est à l'équilibre si le SOFR est publié à {lvl} % sur la fin d'année."})
EN.update({
    "s5_read": (
        "Over {k} quarter-ends, each forecast at {h} horizons ({n} forecasts, not independent), "
        "the model's line failed {m_miss} times (worst {m_worst} bp); the naive line failed "
        "{v_miss} times (worst {v_worst} bp). The price of that safety is the cushion: "
        "{m_cush} bp on average against {v_cush} bp."
    ),
})
FR.update({
    "s5_read": (
        "Sur {k} fins de trimestre, chacune prévue à {h} horizons ({n} prévisions, non "
        "indépendantes), la ligne du modèle a été dépassée {m_miss} fois (pire écart "
        "{m_worst} pb) ; la ligne naïve {v_miss} fois (pire écart {v_worst} pb). Le prix de "
        "cette sécurité est le coussin : {m_cush} pb en moyenne contre {v_cush} pb."
    ),
})
EN.update({
    "tab_how": "How it works",
    "how_title": "How it works",
    "how_body": (
        "Every morning a GitHub job downloads public data (SOFR, the Fed's rates, ON RRP and "
        "the Treasury's cash balance) and runs three forecasts of the next SOFR print: "
        "yesterday's value carried forward (naive), a one-lag autoregression (AR(1)) and our "
        "two-stage LASSO. For month-ends and quarter-ends, a separate quantile model gives a "
        "90% line: the SOFR level a borrower should rarely see exceeded.\n\n"
        "Every model is trained only on data before the day it forecasts (walk-forward), and "
        "every live forecast is logged and scored against the print on the Performance tab."
    ),
    "lim_title": "What this app cannot do",
    "lim_body": (
        "It forecasts SOFR, a benchmark, not the rate a given desk pays: collateral and "
        "counterparty move that. It has no term repo quotes, so it cannot show money saved. "
        "The forecast is a same-day nowcast that GitHub often runs hours late, so it is not "
        "yet available before a 10:00 a.m. funding decision. Year-ends have no model, only "
        "history. Live results cover a few weeks and one month-end."
    ),
    "full_research": "Full research: charts, tables and method notes",
})
FR.update({
    "tab_how": "Fonctionnement",
    "how_title": "Fonctionnement",
    "how_body": (
        "Chaque matin, une tâche GitHub télécharge des données publiques (SOFR, taux de la Fed, "
        "ON RRP et solde du Trésor) et calcule trois prévisions du prochain SOFR : la valeur de "
        "la veille reportée (naïf), une autorégression à un retard (AR(1)) et notre LASSO en "
        "deux étapes. Pour les fins de mois et de trimestre, un modèle de quantiles donne une "
        "ligne à 90 % : le niveau de SOFR qu'un emprunteur devrait rarement voir dépassé.\n\n"
        "Chaque modèle n'apprend que sur les données antérieures au jour prévu (walk-forward), "
        "et chaque prévision en direct est enregistrée et notée face au SOFR publié dans "
        "l'onglet Performance."
    ),
    "lim_title": "Ce que l'application ne fait pas",
    "lim_body": (
        "Elle prévoit le SOFR, un indice, pas le taux payé par un desk donné : le collatéral et "
        "la contrepartie le font varier. Elle n'a pas de cotations de pension à terme, donc "
        "elle ne peut pas montrer d'économies. La prévision est un nowcast du jour que GitHub "
        "lance souvent avec des heures de retard : elle n'est pas encore disponible avant une "
        "décision de financement à 10 h. Les fins d'année n'ont pas de modèle, seulement "
        "l'historique. Le suivi en direct couvre quelques semaines et une fin de mois."
    ),
    "full_research": "Analyse complète : graphiques, tableaux et notes de méthode",
})

STRINGS: dict[str, dict[str, object]] = {
    "en": EN,
    "fr": {k: (v if k in ("months", "weekdays") else _apply(v, _fr_typography))
           for k, v in FR.items()},
}
