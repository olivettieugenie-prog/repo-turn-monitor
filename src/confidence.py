"""Does disagreement between simple forecasts warn of a bad day?

Run from the project root, after model_lasso.py and intervals.py:
    python src/confidence.py

Idea. Three one-day forecasts of the deviation exist every day: the naive
carry-forward (yesterday's value), AR(1), and the two-stage LASSO. When they
agree, the day is "easy"; when they disagree, at least two of them are wrong
by a lot. The spread is their standard deviation, in bp. It is known before
the target day, so it is a fair ex-ante label.

Verdict (December 2026): the spread ranks errors on ordinary days, but since
2024 every turn day falls in the low level, so on turns, the purpose of the
app, it adds nothing to the calendar flag. The app therefore shows this as a
documented result in Research and does not label the live forecast.

Test, walk-forward. Each day is put in a tertile of the spreads of the 250
days before it (high, medium or low confidence). The window is rolling, not
expanding: spreads were much smaller before 2024, and expanding cut points
put almost every recent day in "low". 250 days is also the window of the 80%
interval. The first 250 days build the thresholds and are not scored. For each level the script reports the
number of days, the model's mean absolute error, and the share of outcomes
inside the existing 80% interval (src/intervals.py). It also reports the
Spearman rank correlation between spread and absolute error, overall, on turn
days and since 2024, and the same test on the five-model spread from
model_compare.py, to check that the cheap three-forecast version loses nothing.

Second question: should the interval itself depend on the level? A
confidence-conditional interval (past errors of the same level only) is
compared with the current one on coverage, width and the interval score
(width plus 10 times the miss distance, for an 80% interval; lower is
better). The answer decides what the app does with the label.

Writes
    data/processed/confidence_levels.csv     per-date spread, thresholds, level
    data/processed/confidence_summary.csv    n, MAE and 80% coverage by group and level
    data/processed/confidence_tests.csv      Spearman tests and the interval comparison
    data/processed/confidence_thresholds.csv cut points from the last 250 days of the backtest
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
BURN = 250
WINDOW = 250   # rolling window for the tertile cut points
LEVELS = ("high", "medium", "low")
LIVE_COLS = ["naive", "ar1", "two_stage"]


def spread(frame: pd.DataFrame, cols=LIVE_COLS) -> pd.Series:
    """Standard deviation across the forecasts, bp (ddof=1)."""
    return frame[list(cols)].std(axis=1, ddof=1)


def level_of(s: float, t1: float, t2: float) -> str:
    return "high" if s <= t1 else "medium" if s <= t2 else "low"


def thresholds(past: np.ndarray, window: int = WINDOW) -> tuple[float, float]:
    """Tertile cut points of the last `window` spreads."""
    a, b = np.quantile(np.asarray(past, float)[-window:], (1 / 3, 2 / 3))
    return float(a), float(b)


def walk_levels(sp: pd.Series, burn: int = BURN) -> pd.DataFrame:
    """Tertile cut points from the 250 earlier days only, and each day's level."""
    v = sp.to_numpy(float)
    t1 = np.full(len(v), np.nan)
    t2 = np.full(len(v), np.nan)
    lvl = np.full(len(v), None, dtype=object)
    for i in range(burn, len(v)):
        a, b = thresholds(v[:i])
        t1[i], t2[i], lvl[i] = a, b, level_of(v[i], a, b)
    return pd.DataFrame({"t1": t1, "t2": t2, "level": lvl}, index=sp.index)


def check_no_lookahead(sp: pd.Series) -> None:
    """Changing every spread from day i on must not change levels before i."""
    i = len(sp) // 2
    a = walk_levels(sp)
    bumped = sp.copy()
    bumped.iloc[i:] = bumped.iloc[i:] * 10 + 5
    b = walk_levels(bumped)
    assert a["level"].iloc[:i].equals(b["level"].iloc[:i]), "level uses later spreads"


def load() -> pd.DataFrame:
    oos = pd.read_csv(PROC / "oos_predictions.csv", parse_dates=["date"])
    flags = pd.read_csv(PROC / "daily.csv", parse_dates=["date"],
                        usecols=["date", "month_end", "quarter_end"])
    comp = (pd.read_csv(PROC / "model_comparison.csv", parse_dates=["date"])
              .pivot(index="date", columns="model", values="pred"))
    d = (oos.merge(flags, on="date", how="left")
            .merge(comp, left_on="date", right_index=True, how="left")
            .sort_values("date").reset_index(drop=True))
    d["abs_err"] = (d["y"] - d["two_stage"]).abs()
    d["inside80"] = np.where(d["lo80"].notna(),
                             ((d["y"] >= d["lo80"]) & (d["y"] <= d["hi80"])).astype(float), np.nan)
    d["spread_bp"] = spread(d)
    d["spread_rivals_bp"] = spread(d, list(comp.columns))
    return d


def conditional_interval(d: pd.DataFrame, burn: int = BURN, window: int = 250,
                         min_n: int = 80) -> pd.DataFrame:
    """10th and 90th percentiles of past errors from days of the same level."""
    err = (d["y"] - d["two_stage"]).to_numpy(float)
    lvl = d["level"].to_numpy(object)
    lo = np.full(len(d), np.nan)
    hi = np.full(len(d), np.nan)
    for i in range(burn, len(d)):
        same = err[:i][lvl[:i] == lvl[i]][-window:]
        if len(same) >= min_n:
            a, b = np.quantile(same, (0.10, 0.90))
            lo[i], hi[i] = d.at[i, "two_stage"] + a, d.at[i, "two_stage"] + b
    return pd.DataFrame({"clo80": lo, "chi80": hi}, index=d.index)


def interval_score(lo, hi, y, alpha: float = 0.2) -> np.ndarray:
    lo, hi, y = (np.asarray(v, float) for v in (lo, hi, y))
    return (hi - lo) + (2 / alpha) * (np.clip(lo - y, 0, None) + np.clip(y - hi, 0, None))


def summary(d: pd.DataFrame) -> pd.DataFrame:
    s = d.dropna(subset=["level"])
    groups = {"all": s, "turn days": s[s["month_end"] == 1], "other days": s[s["month_end"] != 1],
              "2024+": s[s["date"].dt.year >= 2024]}
    rows = []
    for g, frame in groups.items():
        for lv in LEVELS:
            f = frame[frame["level"] == lv]
            rows.append({"group": g, "level": lv, "n": len(f), "mae_bp": f["abs_err"].mean(),
                         "n_interval": int(f["inside80"].notna().sum()),
                         "cover80": f["inside80"].mean(),
                         "mean_spread_bp": f["spread_bp"].mean()})
    return pd.DataFrame(rows)


def tests(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = {"all": d, "turn days": d[d["month_end"] == 1], "other days": d[d["month_end"] != 1],
              "2024+": d[d["date"].dt.year >= 2024]}
    for col, label in (("spread_bp", "naive, AR(1), LASSO"),
                       ("spread_rivals_bp", "five stage-two models")):
        for g, f in groups.items():
            f = f.dropna(subset=[col])
            rho, p = spearmanr(f[col], f["abs_err"])
            rows.append({"test": "spearman", "spread": label, "group": g, "n": len(f),
                         "value": float(rho), "p_value": float(p)})
    c = d.dropna(subset=["lo80", "clo80"])
    for g, f in {"all": c, "turn days": c[c["month_end"] == 1],
                 "other days": c[c["month_end"] != 1],
                 "2024+": c[c["date"].dt.year >= 2024]}.items():
        for name, lo, hi in (("current", "lo80", "hi80"), ("conditional", "clo80", "chi80")):
            inside = ((f["y"] >= f[lo]) & (f["y"] <= f[hi])).mean()
            rows += [{"test": f"interval {name}", "spread": "", "group": g, "n": len(f),
                      "value": float(inside), "p_value": np.nan, "metric": "coverage"},
                     {"test": f"interval {name}", "spread": "", "group": g, "n": len(f),
                      "value": float((f[hi] - f[lo]).mean()), "p_value": np.nan, "metric": "width_bp"},
                     {"test": f"interval {name}", "spread": "", "group": g, "n": len(f),
                      "value": float(interval_score(f[lo], f[hi], f["y"]).mean()),
                      "p_value": np.nan, "metric": "interval_score"}]
    out = pd.DataFrame(rows)
    out["metric"] = out["metric"].fillna("rho") if "metric" in out else "rho"
    return out


def main() -> int:
    d = load()
    check_no_lookahead(d["spread_bp"])
    d = d.join(walk_levels(d["spread_bp"]))
    d = d.join(conditional_interval(d))

    lv = d[["date", "naive", "ar1", "two_stage", "spread_bp", "t1", "t2", "level"]].copy()
    num = lv.columns[1:-1]
    lv[num] = lv[num].round(6)
    lv.to_csv(PROC / "confidence_levels.csv", index=False)
    summ = summary(d)
    summ.round(6).to_csv(PROC / "confidence_summary.csv", index=False)
    tst = tests(d)
    tst.round(6).to_csv(PROC / "confidence_tests.csv", index=False)
    t1, t2 = thresholds(d["spread_bp"].dropna().to_numpy())
    pd.DataFrame([{"t1_bp": t1, "t2_bp": t2, "n_days": int(d["spread_bp"].notna().sum()),
                   "last_date": d["date"].max().date().isoformat()}]).round(6).to_csv(
        PROC / "confidence_thresholds.csv", index=False)

    print(summ.round(3).to_string(index=False))
    print()
    print(tst.round(4).to_string(index=False))
    print(f"\nlive thresholds: high <= {t1:.3f} bp < medium <= {t2:.3f} bp < low")
    return 0


if __name__ == "__main__":
    sys.exit(main())
