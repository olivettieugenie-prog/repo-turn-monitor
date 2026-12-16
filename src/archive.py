"""Keep every forward path the live job issues, and score it once the days print.

data/live/forward.csv is replaced on every run, so on its own it only says
what the model thinks today. data/live/forward_archive.csv keeps every run's
20-day path, which is what the app needs to show how the forecast of one turn
moved as the turn came closer, and to score the live record by horizon.

Run from the project root:
    python src/archive.py append                 add data/live/forward.csv to the archive
    python src/archive.py backfill <git-ref>     rebuild the archive from the history of
                                                 the data branch (every commit kept its
                                                 forward.csv, forecast.csv and daily.csv)

Turn rows also carry the calibrated turn quantiles (q50, q90, q95 of SOFR
minus the top of the range, bp) that the app showed for that turn on that
run, computed with roll_cost.turn_quantiles from that run's own state. The
backfill recomputes them from each commit's own files, so nothing from a
later run enters an earlier row.
"""
from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import roll_cost  # noqa: E402

LIVE = ROOT / "data" / "live"
FORWARD = LIVE / "forward.csv"
ARCHIVE = LIVE / "forward_archive.csv"
PROC = ROOT / "data" / "processed"
KEY = ["run_time_utc", "h"]
TURN_KINDS = ("month-end", "quarter-end")
QCOLS = ["q50_bp", "q90_bp", "q95_bp", "turn_horizon"]


def turn_quantile_cols(fwd: pd.DataFrame, daily: pd.DataFrame,
                       live_row: pd.Series | None) -> pd.DataFrame:
    """Add q50_bp, q90_bp, q95_bp and turn_horizon to month- and quarter-end
    rows, as the app computes them for the Next turns table."""
    coefs = pd.read_csv(PROC / "turn_quantile_coefs_horizon.csv")
    policy = roll_cost.median_policy()
    st = roll_cost.build_state(daily, live_row)
    out = fwd.copy()
    for c in QCOLS:
        out[c] = np.nan
    kind = out["kind"].astype(object).where(out["kind"].notna(), "")
    for i in out.index[kind.isin(TURN_KINDS)]:
        left = roll_cost.days_until(st, out.at[i, "date"])
        if not roll_cost.tested(left):
            continue   # beyond the tested horizons: no turn line is logged
        q = roll_cost.turn_quantiles(coefs, kind[i], st.scarcity, st.base_bp, left, policy)
        out.loc[i, QCOLS] = [q["q50"], q["q90"], q["q95"], q["horizon"]]
    return out


def merge(archive: pd.DataFrame | None, fwd: pd.DataFrame) -> pd.DataFrame:
    """Archive plus new rows, one row per (run, horizon), oldest run first."""
    frames = [f for f in (archive, fwd) if f is not None and len(f)]
    a = pd.concat(frames, ignore_index=True) if frames else fwd.iloc[0:0]
    return (a.drop_duplicates(KEY, keep="last")
             .sort_values(KEY).reset_index(drop=True))


def append(forward: Path = FORWARD, archive: Path = ARCHIVE,
           daily: Path = LIVE / "daily.csv", log: Path = LIVE / "forecast.csv") -> pd.DataFrame:
    fwd = pd.read_csv(forward)
    d = pd.read_csv(daily, parse_dates=["date"])
    live = pd.read_csv(log) if log.exists() else None
    row = None
    if live is not None and len(live):
        same = live[live["run_time_utc"] == fwd["run_time_utc"].iloc[0]]
        row = (same if len(same) else live).iloc[-1]
    fwd = turn_quantile_cols(fwd, d, row)
    old = pd.read_csv(archive) if archive.exists() else None
    a = merge(old, fwd)
    archive.parent.mkdir(parents=True, exist_ok=True)
    a.round(6).to_csv(archive, index=False)
    return a


def _show(ref: str, path: str) -> str | None:
    r = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 and r.stdout.strip() else None


def backfill(ref: str) -> pd.DataFrame:
    """Every forward.csv in the history of `ref`, each with the turn
    quantiles from the daily table and log committed alongside it. Runs
    from before the job committed daily.csv keep their path without the
    quantiles, rather than borrowing a later table."""
    shas = subprocess.run(["git", "rev-list", "--reverse", ref], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout.split()
    parts = []
    for sha in shas:
        f, d, log = (_show(sha, f"data/live/{n}") for n in ("forward.csv", "daily.csv",
                                                            "forecast.csv"))
        if f is None:
            continue
        fwd = pd.read_csv(io.StringIO(f))
        if d is None:   # the first runs did not commit daily.csv: no quantiles
            parts.append(fwd.assign(**{c: np.nan for c in QCOLS}))
            continue
        live = pd.read_csv(io.StringIO(log)) if log else None
        row = None
        if live is not None and len(live):
            same = live[live["run_time_utc"] == fwd["run_time_utc"].iloc[0]]
            row = (same if len(same) else live).iloc[-1]
        parts.append(turn_quantile_cols(fwd, pd.read_csv(io.StringIO(d), parse_dates=["date"]),
                                        row))
    a = merge(None, pd.concat(parts, ignore_index=True))
    return a


def score(archive: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Join each archived row to what printed.

    realised_dev_bp   the winsorised deviation the model forecasts (dev_w_bp)
    realised_top_bp   SOFR minus the top of the range (spread_hi_bp), the
                      scale of the turn quantiles and of the chart
    naive_bp          the deviation known on the as-of date, carried forward
    in80              realised deviation inside the 80% range
    below_q90         realised SOFR minus top at or below the turn's q90
    Rows whose date has not printed keep NaN."""
    a = archive.copy()
    a["date"] = pd.to_datetime(a["date"])
    a["as_of_date"] = pd.to_datetime(a["as_of_date"])
    d = daily.set_index("date")
    a["realised_dev_bp"] = a["date"].map(d["dev_w_bp"])
    a["realised_top_bp"] = a["date"].map(d["spread_hi_bp"])
    a["naive_bp"] = a["as_of_date"].map(d["dev_bp"].clip(-25, 25))
    ok = a["realised_dev_bp"].notna()
    a["in80"] = np.where(ok, ((a["realised_dev_bp"] >= a["lo80_bp"])
                              & (a["realised_dev_bp"] <= a["hi80_bp"])).astype(float), np.nan)
    hasq = ok & a["q90_bp"].notna() if "q90_bp" in a else ok & False
    a["below_q90"] = np.where(hasq, (a["realised_top_bp"] <= a.get("q90_bp")).astype(float),
                              np.nan)
    return a


def latest_per_day(scored: pd.DataFrame) -> pd.DataFrame:
    """Several runs can share an as-of date (backup slot, reruns); keep the
    last run for each (as-of date, target date) so no day counts twice."""
    return (scored.sort_values("run_time_utc")
                  .drop_duplicates(["as_of_date", "date"], keep="last"))


def by_horizon(scored: pd.DataFrame, buckets=((1, 1), (2, 5), (6, 10), (11, 20))) -> pd.DataFrame:
    """Live record by horizon bucket: n, MAE of the model and of the naive
    carry-forward, gain over naive, and 80% range coverage."""
    s = latest_per_day(scored).dropna(subset=["realised_dev_bp"])
    rows = []
    for lo, hi in buckets:
        g = s[(s["h"] >= lo) & (s["h"] <= hi)]
        if g.empty:
            continue
        mae = float((g["realised_dev_bp"] - g["forecast_bp"]).abs().mean())
        naive = float((g["realised_dev_bp"] - g["naive_bp"]).abs().mean())
        rows.append({"h_lo": lo, "h_hi": hi, "n": len(g), "mae_bp": mae, "mae_naive_bp": naive,
                     "gain_vs_naive": 1 - mae / naive if naive > 0 else np.nan,
                     "cover80": float(g["in80"].mean()),
                     "n_turn_q90": int(g["below_q90"].notna().sum()),
                     "below_q90": float(g["below_q90"].mean()) if g["below_q90"].notna().any()
                     else np.nan})
    return pd.DataFrame(rows)


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "append":
        a = append()
        print(f"archive: {a['run_time_utc'].nunique()} runs, {len(a)} rows; wrote {ARCHIVE}")
        return 0
    if len(sys.argv) >= 3 and sys.argv[1] == "backfill":
        a = backfill(sys.argv[2])
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        a.round(6).to_csv(ARCHIVE, index=False)
        print(f"backfill: {a['run_time_utc'].nunique()} runs, {len(a)} rows; wrote {ARCHIVE}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
