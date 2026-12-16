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
from market_calendar import next_business_day, previous_business_day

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
    if kind == "year-end" or q is None:
        return t["client_line1_ye"].format(**args) + "\n" + t["client_line2_ye"].format(**args)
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
