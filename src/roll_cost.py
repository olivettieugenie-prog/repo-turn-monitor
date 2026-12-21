"""Term versus roll: the expected cost of rolling overnight across a window.

Pure functions with pandas and numpy only, so the app can run them without
scikit-learn. The window is [start, end): cash is placed on each settlement
day d with start <= d < end, and each placement accrues interest for the
calendar days to the next settlement day, or to `end` if sooner. A Friday
placement therefore carries the weekend. Both legs are act/360, so the
day-weighted average overnight rate is directly comparable to a term quote.

Rate on each day, as SOFR = top of range + (base + deviation) / 100:
  ordinary day  the two-stage forecast for the first day it covers (the live
                log), then the AR(1) recursion dev' = c + phi * dev, which
                decays toward its long-run level; base held at the trailing
                60-day median. Its 90th percentile adds the 90th percentile of
                the last 250 one-day forecast errors.
  month-end and quarter-end
                the turn quantile model (src/turn_quantiles.py), evaluated
                from its exported coefficients at the current scarcity state;
                with the per-horizon file, at the horizon closest to the
                settlement days left and with its split-conformal shift.
  year-end      no model. The rest of the window is priced as usual and the
                year-end is left out of the average; the result reports
                the year-end prints of every past year (history, not a
                forecast) and the print at which the quote would break even
                once the year-end days are included.

The 90th percentile roll cost puts every day at its own 90th percentile at
once. That is a stress case rather than the 90th percentile of the average,
which would need the joint distribution of daily errors: read it as an upper
reference.

A window containing an FOMC decision or its effective day is not priced:
the cost depends on a policy path the model does not have.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from market_calendar import (business_days, fomc_meetings, next_business_day,
                             previous_business_day)

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ["is_qe", "rrp_bn_lag1", "tga_bn_lag1", "base_bp"]
# Used only by the one-day turn fit: SOFR minus the top of the range on the
# state's data date (turn_quantiles.SPECS; the deployed spec per horizon is in turn_quantile_coefs_horizon.csv).
EXTRA = ["last_spread"]


def predict_row(r: pd.Series, x: dict) -> float:
    """intercept + sum(coef * x); an extra input with a zero or missing
    coefficient is not needed in x."""
    out = float(r["intercept"])
    for f in FEATURES + EXTRA:
        c = float(r.get(f, 0.0)) if pd.notna(r.get(f, 0.0)) else 0.0
        if c != 0.0:
            out += c * float(x[f])
    return out
WINSOR_BP = 25.0


# ---------------------------------------------------------------- calendar
def roll_days(start, end) -> pd.DataFrame:
    """Settlement days in [start, end) with the calendar days each accrues."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if end <= start:
        return pd.DataFrame({"date": pd.DatetimeIndex([]), "days": []})
    days = business_days(start, end - pd.Timedelta(days=1))
    nxt = [min(next_business_day(d), end) for d in days]
    return pd.DataFrame({"date": days, "days": [(n - d).days for d, n in zip(days, nxt)]})


def turn_kind(d) -> str | None:
    """month-end, quarter-end or year-end if d is the month's last settlement day."""
    d = pd.Timestamp(d)
    if next_business_day(d).month == d.month:
        return None
    if d.month == 12:
        return "year-end"
    return "quarter-end" if d.month in (3, 6, 9) else "month-end"


def upcoming_turns(after, until) -> list[tuple[pd.Timestamp, str]]:
    days = business_days(pd.Timestamp(after), pd.Timestamp(until))
    return [(d, k) for d in days if (k := turn_kind(d))]


def fomc_in_window(start, end) -> list[pd.Timestamp]:
    """Decision days whose meeting or effective day touches [start, end)."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    hits = []
    for _, m in fomc_meetings().iterrows():
        eff = next_business_day(m["meeting_end"])
        if (m["meeting_start"] < end and m["meeting_end"] >= start) or (start <= eff < end):
            hits.append(m["meeting_end"])
    return hits


# ------------------------------------------------------------------ inputs
@dataclass
class State:
    anchor_date: pd.Timestamp    # first day with a model forecast
    anchor_dev: float            # its deviation forecast, bp
    base_bp: float               # trailing 60-day median of SOFR minus top
    target_hi: float             # top of the target range, percent
    ar_c: float
    ar_phi: float
    err_q90: float               # 90th percentile of one-day errors, bp
    scarcity: dict = field(default_factory=dict)   # rrp_bn_lag1, tga_bn_lag1


def ar1_coefs(daily: pd.DataFrame, window: int = 500) -> tuple[float, float]:
    """AR(1) of tomorrow's winsorised deviation on today's, last `window` days:
    the first stage of the two-stage model, by least squares."""
    d = daily.sort_values("date")
    x = d["dev_bp"].clip(-WINSOR_BP, WINSOR_BP)
    y = d["dev_w_bp"].shift(-1)
    ok = x.notna() & y.notna()
    x, y = x[ok].iloc[-window:].to_numpy(), y[ok].iloc[-window:].to_numpy()
    phi, c = np.polyfit(x, y, 1)
    return float(c), float(phi)


# The turn model is scored at 1, 5, 10 and 15 settlement days ahead. A turn
# further out would reuse the 15-day fit: an extrapolation that would look
# like a validated forecast (peer review, 16 Dec 2026), so none is shown.
MAX_TESTED_DAYS = 15


def tested(days_left: int) -> bool:
    return days_left <= MAX_TESTED_DAYS


def horizon_for(days_left: int, horizons) -> int:
    """The scored horizon closest to the settlement days left; ties go shorter."""
    return min(sorted(horizons), key=lambda h: abs(h - days_left))


def days_until(st: State, d) -> int:
    """Settlement days from the state's data date to turn d: the state is as
    of the day before the anchor, so a turn h days later is horizon h."""
    as_of = previous_business_day(st.anchor_date)
    return len(business_days(as_of + pd.Timedelta(days=1), pd.Timestamp(d)))


MEDIAN_BIAS = ROOT / "data" / "processed" / "turn_median_bias.csv"


def median_policy() -> pd.DataFrame:
    """Which (type, horizon) cells keep the raw median (turn_quantiles.py)."""
    return pd.read_csv(MEDIAN_BIAS).set_index(["type", "horizon"])


def turn_quantiles(coefs: pd.DataFrame, kind: str, scarcity: dict, base_bp: float,
                   days_left: int | None = None, policy: pd.DataFrame | None = None) -> dict:
    """q50, q90, q95 of SOFR minus top of range, bp, for a month- or quarter-end.

    With the per-horizon file (turn_quantile_coefs_horizon.csv) it uses the
    horizon closest to `days_left` and adds that horizon's split-conformal
    shift, and the result carries the horizon used. With the single fit
    (turn_quantile_coefs.csv) it is the raw day-before model."""
    x = {"is_qe": float(kind == "quarter-end"), "base_bp": base_bp, **scarcity}
    out = {}
    if "horizon" in coefs.columns:
        h = horizon_for(1 if days_left is None else days_left, coefs["horizon"].unique())
        coefs = coefs[coefs["horizon"] == h]
        out["horizon"] = int(h)
    shift = (coefs["shift"].to_numpy(float).copy() if "shift" in coefs.columns
             else np.zeros(len(coefs)))
    if policy is not None and "horizon" in out:
        row = policy.loc[(kind, out["horizon"])]
        out["median_calibrated"] = bool(row["use_calibrated"])
        out["median_at_or_below"] = float(row["at_or_below_used"])
        if not row["use_calibrated"]:
            shift[list(coefs["quantile"]).index("q50")] = 0.0   # keep the raw median
    q = [predict_row(r, x) for _, r in coefs.iterrows()]
    q = np.maximum.accumulate(np.asarray(q) + shift)
    out.update(zip(coefs["quantile"], q))
    return out


def line_drivers(coefs: pd.DataFrame, kind: str, scarcity: dict, base_bp: float,
                 days_left: int, daily: pd.DataFrame, quantile: str = "q90") -> dict:
    """What moves a turn's line away from an average past turn: for each input
    of the fit at that horizon, coefficient times (today's value minus its
    mean over past month- and quarter-ends), in bp. The calibration shift is
    the same for every turn, so it drops out. Inputs with a zero coefficient
    are left out; the contributions sum to the line minus the average line."""
    h = horizon_for(days_left, coefs["horizon"].unique())
    r = coefs[(coefs["horizon"] == h) & (coefs["quantile"] == quantile)].iloc[0]
    d = daily.sort_values("date").reset_index(drop=True)
    turns = d[(d["month_end"] == 1) & (d["year_end"] == 0)]
    past = pd.DataFrame({"is_qe": turns["quarter_end"].astype(float),
                         "rrp_bn_lag1": turns["rrp_bn_lag1"], "tga_bn_lag1": d["tga_bn_lag1"].shift(1).loc[turns.index],
                         "base_bp": turns["base_bp"],
                         "last_spread": d["spread_hi_bp"].shift(1).loc[turns.index]})
    x = {"is_qe": float(kind == "quarter-end"), "base_bp": base_bp, **scarcity}
    out = {}
    for f in FEATURES + EXTRA:
        c = float(r.get(f, 0.0) or 0.0)
        if c != 0.0 and f in x:
            out[f] = c * (float(x[f]) - float(past[f].mean()))
    return out


def cutoff_scarcity(d: pd.DataFrame, live_row: pd.Series) -> dict:
    """ON RRP and TGA as of the forecast's data cutoff (its as-of date), not
    the latest values downloaded when the job ran. The job often runs after
    the target day, when a newer ON RRP is already out (peer review, 16 Dec
    2026: 23 of 24 scored rows logged an ON RRP dated on or after the target).
    The backtest's state is the as-of day's ON RRP (published 1:15 p.m. ET
    that day); TGA is the last balance before the as-of day, which the Daily
    Treasury Statement has published by then. Falls back to the logged levels
    when the as-of row is missing."""
    row = d[d["date"] == pd.Timestamp(live_row["as_of_date"])] if "as_of_date" in live_row else d.iloc[0:0]
    if len(row):
        r = row.iloc[-1]
        rrp = r["rrp_bn_t"] if pd.notna(r.get("rrp_bn_t")) else r["rrp_bn_lag1"]
        if pd.notna(rrp) and pd.notna(r["tga_bn_lag1"]):
            return {"rrp_bn_lag1": float(rrp), "tga_bn_lag1": float(r["tga_bn_lag1"])}
    return {"rrp_bn_lag1": float(live_row["rrp_bn"]), "tga_bn_lag1": float(live_row["tga_bn"])}


def build_state(daily: pd.DataFrame, live_row: pd.Series | None = None,
                oos: pd.DataFrame | None = None) -> State:
    """Pricing state from the latest live forecast if there is one, otherwise
    from the last row of daily.csv (one AR step ahead of its deviation)."""
    c, phi = ar1_coefs(daily)
    d = daily.sort_values("date")
    last = d.iloc[-1]
    def last_spread(anchor: pd.Timestamp) -> float:
        """SOFR minus top of range on the state's data date, the day before
        the anchor (or the latest print before it)."""
        known = d[d["date"] <= previous_business_day(anchor)]
        return float((known if len(known) else d)["spread_hi_bp"].iloc[-1])

    if live_row is not None:
        anchor = pd.Timestamp(live_row["target_date"])
        return State(anchor_date=anchor,
                     anchor_dev=float(live_row["forecast_bp"]),
                     base_bp=float(live_row["base_bp"]),
                     target_hi=float(live_row["target_hi"]), ar_c=c, ar_phi=phi,
                     err_q90=float(live_row["upper_bp"] - live_row["forecast_bp"]),
                     scarcity={**cutoff_scarcity(d, live_row),
                               "last_spread": last_spread(anchor)})
    err_q90 = np.nan
    if oos is not None:
        e = (oos["y"] - oos["two_stage"]).dropna().to_numpy()[-250:]
        err_q90 = float(np.quantile(e, 0.9))
    rrp = last["rrp_bn_t"] if pd.notna(last["rrp_bn_t"]) else last["rrp_bn_lag1"]
    anchor = next_business_day(last["date"])
    return State(anchor_date=anchor,
                 anchor_dev=c + phi * float(np.clip(last["dev_bp"], -WINSOR_BP, WINSOR_BP)),
                 base_bp=float(d["spread_hi_bp"].iloc[-60:].median()),
                 target_hi=float(last["target_hi"]), ar_c=c, ar_phi=phi, err_q90=err_q90,
                 scarcity={"rrp_bn_lag1": float(rrp), "tga_bn_lag1": float(last["tga_bn_lag1"]),
                           "last_spread": last_spread(anchor)})


# ------------------------------------------------------------------- price
def day_rates(days: pd.DataFrame, st: State, coefs: pd.DataFrame,
              forward: pd.DataFrame | None = None) -> pd.DataFrame:
    """Central and 90th percentile rate, percent, for every day in the window.

    Ordinary days inside the live job's forward path (data/live/forward.csv)
    take its tested forecast and 90th percentile; days beyond it follow the
    AR(1) decay from the anchor."""
    fwd = ({pd.Timestamp(r["date"]): r for _, r in forward.iterrows()}
           if forward is not None else {})
    out = days.copy()
    out["kind"] = [turn_kind(d) for d in out["date"]]
    policy = median_policy() if "horizon" in coefs.columns and MEDIAN_BIAS.exists() else None
    steps = {d: i for i, d in enumerate(business_days(st.anchor_date, out["date"].max()))} \
        if len(out) else {}
    central, high = [], []
    for d, kind in zip(out["date"], out["kind"]):
        if kind in ("month-end", "quarter-end"):
            q = turn_quantiles(coefs, kind, st.scarcity, st.base_bp, days_until(st, d), policy)
            central.append(st.target_hi + q["q50"] / 100)
            high.append(st.target_hi + q["q90"] / 100)
            continue
        if d in fwd:
            r = fwd[d]
            central.append(r["target_hi"] + (r["base_bp"] + r["forecast_bp"]) / 100)
            high.append(r["target_hi"] + (r["base_bp"] + r["p90_bp"]) / 100)
            continue
        dev = st.anchor_dev
        for _ in range(steps[d]):
            dev = st.ar_c + st.ar_phi * dev
        central.append(st.target_hi + (st.base_bp + dev) / 100)
        high.append(st.target_hi + (st.base_bp + dev + st.err_q90) / 100)
    out["central_pct"], out["p90_pct"] = central, high
    return out


def weighted_rate(rates, days) -> float:
    """Day-weighted average rate: what one placement for the whole window earns."""
    days = np.asarray(days, float)
    return float(np.sum(np.asarray(rates, float) * days) / days.sum())


def price(start, end, quote_pct: float, st: State, coefs: pd.DataFrame,
          forward: pd.DataFrame | None = None) -> dict:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    days = roll_days(start, end)
    res = {"days": days, "n_days": int(days["days"].sum()) if len(days) else 0,
           "fomc": fomc_in_window(start, end), "year_end": [], "too_early": False}
    if days.empty:
        return res
    res["year_end"] = [d for d in days["date"] if turn_kind(d) == "year-end"]
    res["too_early"] = bool(days["date"].min() < st.anchor_date)
    if res["fomc"] or res["too_early"]:
        return res
    res["untested"] = [d for d in days["date"] if turn_kind(d) in ("month-end", "quarter-end")
                       and not tested(days_until(st, d))]
    if res["untested"]:
        return res
    is_ye = days["date"].isin(res["year_end"])
    rest = days[~is_ye]
    if rest.empty:
        res["ye_days"] = int(days["days"].sum())
        res["ye_breakeven_bp"] = (quote_pct - st.target_hi) * 100
        return res
    r = day_rates(rest, st, coefs, forward)
    central = weighted_rate(r["central_pct"], r["days"])
    high = weighted_rate(r["p90_pct"], r["days"])
    res.update(rates=r, central_pct=central, p90_pct=high,
               breakeven_bp=(central - quote_pct) * 100,
               breakeven_p90_bp=(high - quote_pct) * 100)
    if is_ye.any():
        ye_days = int(days.loc[is_ye, "days"].sum())
        total = int(days["days"].sum())
        # Year-end rate that makes the whole-window central roll equal the quote.
        r_ye = (quote_pct * total - central * int(rest["days"].sum())) / ye_days
        res.update(ye_days=ye_days, ye_breakeven_bp=(r_ye - st.target_hi) * 100)
    return res


def year_end_history(daily: pd.DataFrame) -> pd.DataFrame:
    """SOFR minus the top of the range on every past year-end in the data,
    with the trailing 60-day median of that spread known the day before
    (base_bp) and the year-end premium over it (premium_bp).

    The raw prints mix regimes: from 2020 to 2022 reserves were abundant and
    every year-end printed near the bottom of the range. The premium over
    the median removes the regime level, as the one-day model's target does,
    so past premiums can be laid on today's median."""
    ye = daily[daily["year_end"] == 1][["date", "spread_hi_bp", "base_bp"]]
    ye = ye.rename(columns={"spread_hi_bp": "printed_bp"}).reset_index(drop=True)
    ye["premium_bp"] = ye["printed_bp"] - ye["base_bp"]
    return ye


def verdict(res: dict) -> str | None:
    """'term' if the quote is below the central roll cost, 'insure' if it sits
    between the central and the 90th percentile, 'roll' if above both."""
    if "central_pct" not in res or res["year_end"]:
        return None
    if res["breakeven_bp"] > 0:
        return "term"
    return "insure" if res["breakeven_p90_bp"] > 0 else "roll"
