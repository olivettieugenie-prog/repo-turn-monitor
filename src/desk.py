"""Desk view logic: the morning note, flags, staleness and live track record.

Pure functions, so tests can call them without Streamlit. Every sentence comes
from a fixed template in src/i18n.py; only numbers, dates and the listed flags
are filled in, so nothing is generated freely.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from i18n import STRINGS, num
from market_calendar import is_business_day, next_business_day, previous_business_day

ET = ZoneInfo("America/New_York")
FLAG_KEYS = ["month_end", "quarter_end", "year_end", "mid_settle", "month_start", "rate_change"]
MIN_SCORED = 20
FLAT_BP = 0.5  # below this the note says "in line with" rather than above/below


def long_date(ts, lang: str) -> str:
    t = STRINGS[lang]
    ts = pd.Timestamp(ts)
    return f"{t['weekdays'][ts.day_of_week]} {ts.day} {t['months'][ts.month - 1]} {ts.year}"


def run_time_et(run_utc: str, lang: str) -> str:
    ts = pd.Timestamp(run_utc).tz_convert(ET)
    return f"{long_date(ts, lang)} {ts:%H:%M}"


def flags_in_play(row: pd.Series, lang: str) -> list[str]:
    t = STRINGS[lang]
    return [t[f"flag_{k}"] for k in FLAG_KEYS if int(row.get(k, 0) or 0) == 1]


def today_et() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(ET).date())


def is_stale(target, today=None) -> bool:
    """Stale when the target is more than one business day before today."""
    today = pd.Timestamp(today) if today is not None else today_et()
    return pd.Timestamp(target) < previous_business_day(today)


PRINT_HOUR_ET = 8   # SOFR for day D is published at about 8:00 a.m. ET on D+1


def print_time_utc(target) -> pd.Timestamp:
    """When SOFR for `target` is published: 8:00 a.m. ET on the next
    settlement day, in UTC (daylight saving handled by the time zone)."""
    d = next_business_day(pd.Timestamp(target))
    return pd.Timestamp(d.year, d.month, d.day, PRINT_HOUR_ET, tz=ET).tz_convert("UTC")


def issued_before_print(run_utc, target) -> bool:
    """True when the forecast was written before its outcome existed."""
    return pd.Timestamp(run_utc) < print_time_utc(target)


# The daily job's first cron slot (.github/workflows/daily.yml), in UTC. It
# runs Monday to Friday; on a settlement holiday no new SOFR exists, so the
# next run that brings new data is the next business day's.
RUN_SLOT_UTC = (14, 37)


def next_run_utc(last_run_utc) -> pd.Timestamp:
    """The first scheduled slot on a business day after the last run."""
    last = pd.Timestamp(last_run_utc).tz_convert("UTC")
    hour, minute = RUN_SLOT_UTC
    day = last.normalize().tz_localize(None)
    while True:
        slot = pd.Timestamp(day.year, day.month, day.day, hour, minute, tz="UTC")
        if slot > last and is_business_day(day):
            return slot
        day += pd.Timedelta(days=1)


def next_update_line(last_run_utc, lang: str, now_utc=None) -> str:
    """When the header's dates should next move, or that the run is late."""
    t = STRINGS[lang]
    now = pd.Timestamp(now_utc) if now_utc is not None else pd.Timestamp.now(tz="UTC")
    slot = next_run_utc(last_run_utc)
    key = "hdr_next_late" if now > slot else "hdr_next"
    return t[key].format(when=run_time_et(slot, lang))


# When each input for day D is surely out, in New York time: (settlement days
# after D, hour, minute). Each is the source's usual release plus a margin:
# SOFR and EFFR at about 8:00 and 9:00 a.m. on D+1, ON RRP results after the
# 1:15 p.m. close on D, the Daily Treasury Statement at 4:00 p.m. on D+1.
SURELY_OUT_ET = {"rates": (1, 10, 0), "rrp": (0, 14, 30), "tga": (1, 17, 0)}


def latest_published(kind: str, at_utc) -> pd.Timestamp:
    """The latest day whose `kind` input was surely published by `at_utc`."""
    lag, hour, minute = SURELY_OUT_ET[kind]
    at = pd.Timestamp(at_utc).tz_convert(ET)
    d = pd.Timestamp(at.date())
    if not is_business_day(d):
        d = previous_business_day(d)
    while True:
        out = d
        for _ in range(lag):
            out = next_business_day(out)
        if pd.Timestamp(out.year, out.month, out.day, hour, minute, tz=ET) <= at:
            return d
        d = previous_business_day(d)


def run_got_inputs(kind: str, got, run_utc) -> bool:
    """True when a run received every day of `kind` that was out when it ran.
    Judges the run itself: a date that is old only because the next run has
    not started yet is not a failure (the header says when that run is due)."""
    return pd.Timestamp(got) >= latest_published(kind, run_utc)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a hit rate of k out of n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(c - h), float(c + h)


def morning_note(row: pd.Series, lang: str) -> tuple[str, str]:
    t = STRINGS[lang]
    n = lambda x, dec=1, sign=False: num(x, dec, lang, sign)  # noqa: E731
    f = float(row["forecast_bp"])
    args = {"target": long_date(row["target_date"], lang),
            "f": n(f, 1, True), "abs": n(abs(f), 1),
            "lo": n(row["lower_bp"], 1, True), "hi": n(row["upper_bp"], 1, True),
            "sofr": n(row["implied_sofr_pct"], 2)}
    if abs(f) < FLAT_BP:
        line1 = t["note_flat"].format(**args)
    else:
        line1 = t["note_line1"].format(direction=t["dir_above" if f > 0 else "dir_below"], **args)
    lv = {"rrp": n(row["rrp_bn"], 1), "drrp": n(row["d_rrp_bn"], 1, True),
          "tga": n(row["tga_bn"], 0), "dtga": n(row["d_tga_bn"], 0, True)}
    flags = flags_in_play(row, lang)
    line2 = (t["note_line2_flags"].format(flags=", ".join(flags), **lv) if flags
             else t["note_line2_none"].format(**lv))
    return line1, line2


def client_note(kind: str, date, days_left: int, q: dict | None, analog_bp: pd.Series,
                lang: str) -> str:
    """Two lines for a client, from a fixed template: when the turn is, what
    the model expects against the top of the range and its 90% bound, and
    what the closest past turns printed. Year-ends, which have no model,
    get the history-only variant. Only the numbers change."""
    t = STRINGS[lang]
    n = lambda x, dec=1, sign=True: num(x, dec, lang, sign)  # noqa: E731
    args = {"Kind": t[f"note_kind_{kind}"], "days": days_left, "date": long_date(date, lang),
            "kinds": t[f"turns_{kind}"], "a": n(analog_bp.min(), 0), "b": n(analog_bp.max(), 0)}
    if kind == "year-end":
        return t["client_line1_ye"].format(**args) + "\n" + t["client_line2_ye"].format(**args)
    if q is None:   # beyond the tested horizons: analogs only, no model line
        return t["client_line1_far"].format(**args) + "\n" + t["client_line2"].format(**args)
    args.update(q50=n(q["q50"]), q90=n(q["q90"]))
    return t["client_line1"].format(**args) + "\n" + t["client_line2"].format(**args)


def track_record(live: pd.DataFrame) -> dict:
    """Scored days (latest run per target), interval hit rate and RMSE of the
    model and of AR(1) on exactly those days."""
    start = live["target_date"].min()
    s = live.dropna(subset=["realised_bp"])
    out = {"start": start, "n": len(s)}
    if len(s) >= MIN_SCORED:
        e, ea = s["realised_bp"] - s["forecast_bp"], s["realised_bp"] - s["ar1_bp"]
        out.update(hit=float(s["hit"].mean()),
                   rmse=float(np.sqrt(np.mean(e ** 2))),
                   rmse_ar1=float(np.sqrt(np.mean(ea ** 2))))
    return out


DAY_TYPES = ["turn", "pre_turn", "month_start", "mid_settle", "other"]


def day_types(daily: pd.DataFrame) -> pd.Series:
    """One type per settlement day, first match wins: turn (any month-end),
    pre_turn (the 1 to 3 settlement days before a month-end), month_start,
    mid_settle (mid-month coupon settlement), other. Indexed by date."""
    d = daily.sort_values("date").reset_index(drop=True)
    me = d["month_end"].to_numpy() == 1
    nxt = np.full(len(d), np.inf)
    upcoming = np.inf
    for i in range(len(d) - 1, -1, -1):
        nxt[i] = upcoming - i
        if me[i]:
            upcoming = i
    kind = np.select([me, (nxt >= 1) & (nxt <= 3), d["month_start"] == 1, d["mid_settle"] == 1],
                     ["turn", "pre_turn", "month_start", "mid_settle"], "other")
    return pd.Series(kind, index=d["date"])


def error_by_day_type(oos: pd.DataFrame, daily: pd.DataFrame,
                      since: str | None = None) -> pd.DataFrame:
    """Walk-forward one-day errors grouped by the type of the target day:
    mean absolute error of the two-stage model, AR(1) and naive, and the
    model's bias (mean of outcome minus forecast; positive = printed above),
    all in bp of the winsorised deviation."""
    o = oos.copy()
    if since is not None:
        o = o[o["date"] >= pd.Timestamp(since)]
    o["type"] = o["date"].map(day_types(daily))
    rows = []
    for t in DAY_TYPES:
        g = o[o["type"] == t]
        if not len(g):
            continue
        rows.append({"type": t, "n": len(g),
                     "mae_model": float((g["y"] - g["two_stage"]).abs().mean()),
                     "mae_ar1": float((g["y"] - g["ar1"]).abs().mean()),
                     "mae_naive": float((g["y"] - g["naive"]).abs().mean()),
                     "bias_model": float((g["y"] - g["two_stage"]).mean())})
    return pd.DataFrame(rows)


# ------------------------------------------------- published SOFR scorecard
# Added after the 16 Dec 2026 peer review. The Forecast page shows a SOFR
# level and an 80% range in percent. The deviation score (column `hit`) tests
# the model's own target, the capped gap to the realised day's 60-day median,
# with the realised top of the range. On 10 Dec 2026 the forecast assumed a
# 4.00% top (FOMC decision not yet in the table, flagged range_unconfirmed),
# the top was 4.25%, SOFR printed 4.15% against a 3.88-3.93% range, and the
# deviation score still counted a hit. The level score below compares the
# exact numbers the page showed with the published rate.
LEVEL_TOL = 1e-9
DESK_CUTOFF_HOUR_ET = 10   # a funding desk's morning: 10:00 a.m. ET on the settlement day


def level_hit(row: pd.Series) -> float:
    """1 when published SOFR fell inside the displayed SOFR range, 0 when
    not, NaN when unscored or no range was shown."""
    y, lo, hi = row.get("realised_sofr_pct"), row.get("implied_sofr_lo_pct"), row.get("implied_sofr_hi_pct")
    if pd.isna(y) or pd.isna(lo) or pd.isna(hi):
        return np.nan
    return float(lo - LEVEL_TOL <= y <= hi + LEVEL_TOL)


def level_scorecard(scored: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """Published-SOFR score of the latest run per target: hits of the shown
    range, mean absolute error of the shown level in bp, and the naive level
    (published SOFR on the as-of date) on the same days."""
    s = scored.dropna(subset=["realised_bp"]).copy()
    sofr = daily.set_index("date")["sofr"]
    s["naive_sofr"] = pd.to_datetime(s["as_of_date"]).map(sofr)
    s["level_hit"] = s.apply(level_hit, axis=1)
    err = (s["realised_sofr_pct"] - s["implied_sofr_pct"]).abs() * 100
    err_n = (s["realised_sofr_pct"] - s["naive_sofr"]).abs() * 100
    unconf = s.get("range_unconfirmed", pd.Series(0, index=s.index)).fillna(0).astype(int) == 1
    return {"n": int(s["level_hit"].notna().sum()), "hits": int(s["level_hit"].sum()),
            "mae_bp": float(err.mean()), "mae_naive_bp": float(err_n.mean()),
            "n_naive": int(s["naive_sofr"].notna().sum()),
            "misses_unconfirmed": int(((s["level_hit"] == 0) & unconf).sum()),
            "dev_hits": int(s["hit"].sum()) if "hit" in s else None,
            "frame": s}


def level_benchmarks(frame: pd.DataFrame) -> pd.DataFrame:
    """Our SOFR level beside its two benchmarks on the same days, as the
    reference site's model table: mean absolute error, bias (print minus
    forecast, so positive means the forecast was too low), worst miss, the
    share of days each was closest to the print (ties split evenly), and the
    gain in mean error over naive. Takes level_scorecard's frame.

    AR(1) is put on the level scale the same way the model is: the target's
    top of range plus the 60-day median plus its deviation forecast."""
    s = frame.copy()
    # Naive: published SOFR on the as-of date, from the daily table, else as
    # logged at issuance (runs from 17 Dec 2026 store it).
    if "naive_sofr_pct" in s:
        s["naive_sofr"] = s.get("naive_sofr", pd.Series(float("nan"), index=s.index)) \
            .fillna(s["naive_sofr_pct"])
    s = s.dropna(subset=["realised_sofr_pct", "implied_sofr_pct"])
    has_naive = "naive_sofr" in s and s["naive_sofr"].notna().any()
    if has_naive:
        s = s.dropna(subset=["naive_sofr"])
    if not len(s):
        return pd.DataFrame()
    fc = {"model": s["implied_sofr_pct"]}
    if "ar1_bp" in s and s["ar1_bp"].notna().all():
        fc["ar1"] = s["implied_sofr_pct"] + (s["ar1_bp"] - s["forecast_bp"]) / 100
    if has_naive:
        fc["naive"] = s["naive_sofr"]
    err = pd.DataFrame({k: (s["realised_sofr_pct"] - v) * 100 for k, v in fc.items()})
    a = err.abs().round(6)
    best = a.eq(a.min(axis=1), axis=0)
    share = best.div(best.sum(axis=1), axis=0).sum() / len(a)
    mae_naive = a["naive"].mean() if "naive" in a else float("nan")
    rows = []
    for k in err:
        rows.append({"model": k, "n": len(a), "mae_bp": a[k].mean(), "bias_bp": err[k].mean(),
                     "worst_bp": a[k].max(), "closest_share": share[k],
                     "gain_vs_naive": (1 - a[k].mean() / mae_naive)
                     if k != "naive" and mae_naive == mae_naive and mae_naive else float("nan")})
    order = {"model": 0, "ar1": 1, "naive": 2}
    return pd.DataFrame(rows).sort_values("model", key=lambda c: c.map(order)).reset_index(drop=True)


def desk_cutoff_utc(target) -> pd.Timestamp:
    t = pd.Timestamp(target)
    return pd.Timestamp(t.year, t.month, t.day, DESK_CUTOFF_HOUR_ET, tz=ET).tz_convert("UTC")


def forecast_status(target, now_utc=None) -> str:
    """Whether a next-print forecast is still usable (review, 21 Dec 2026):
    "current"      before the 10:00 a.m. ET desk cutoff on its target day
    "after_cutoff" on the target day, after the cutoff: funding is decided
    "expired"      the target day is over in New York; show the print instead
    A page should not headline an expired forecast."""
    now = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    now = now.tz_localize("UTC") if now.tzinfo is None else now
    t = pd.Timestamp(target)
    if now.tz_convert(ET).date() > t.date():
        return "expired"
    return "current" if now < desk_cutoff_utc(t) else "after_cutoff"


def timing(log: pd.DataFrame) -> dict:
    """When the first forecast for each target was issued, against two
    clocks: the print (8:00 a.m. ET the next business day) and a desk cutoff
    (10:00 a.m. ET on the settlement day itself, when funding is decided).
    Also the business days between the first and last target with no
    forecast at all."""
    log = log.copy()
    log["run"] = pd.to_datetime(log["run_time_utc"], utc=True)
    first = log.sort_values("run").groupby("target_date", as_index=False).first()
    scored = first.dropna(subset=["realised_bp"]) if "realised_bp" in first else first
    by_print = sum(issued_before_print(r, t) for r, t in zip(scored["run"], scored["target_date"]))
    by_cut = sum(r < desk_cutoff_utc(t) for r, t in zip(scored["run"], scored["target_date"]))
    late_day = sum(r.tz_convert(ET).date() > pd.Timestamp(t).date()
                   for r, t in zip(scored["run"], scored["target_date"]))
    targets = pd.to_datetime(first["target_date"])
    days, d = [], targets.min()
    while d <= targets.max():
        days.append(d)
        d = next_business_day(d)
    missing = [x for x in days if x not in set(targets)]
    return {"n": len(scored), "before_print": int(by_print), "by_cutoff": int(by_cut),
            "after_day": int(late_day), "missing": missing, "first": first}
