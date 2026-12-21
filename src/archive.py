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
run, computed with roll_cost.turn_quantiles from that run's own state.

Provenance (review of 21 Dec 2026). The archive is append-only: a row, once
written, is never replaced, so a rerun cannot rewrite what was published.
Each new row records the code commit that produced it (model_sha), a hash of
the turn coefficient and median-policy files it used (coefs_hash), when it was
archived (archived_utc) and how its quantiles were obtained (q_source: "live"
for the daily job, "backfill" for a reconstruction). The backfill recomputes
quantiles from each data commit's own daily table and log, but with the
coefficients of the source checkout it runs from, so it only fills runs the
archive does not hold yet. The November 2026 rows were backfilled on 10 Dec
2026, before these columns existed: their q_source is empty, and their
quantiles came from the coefficients of that day's checkout.
"""
from __future__ import annotations

import hashlib
import io
import os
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
PROVENANCE = ["model_sha", "coefs_hash", "archived_utc", "q_source"]
COEF_FILES = ("turn_quantile_coefs_horizon.csv", "turn_median_bias.csv")


def provenance(source: str) -> dict:
    """Code commit, hash of the turn-model files, archive time and source."""
    sha = os.environ.get("GITHUB_SHA")
    if not sha:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        sha = r.stdout.strip() if r.returncode == 0 else ""
    h = hashlib.sha256()
    for name in COEF_FILES:
        p = PROC / name
        h.update(p.read_bytes() if p.exists() else b"")
    return {"model_sha": sha[:12], "coefs_hash": h.hexdigest()[:12],
            "archived_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%MZ"),
            "q_source": source}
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
    """Archive plus new rows, one row per (run, horizon), oldest run first.
    A row already in the archive wins over a new row with the same key."""
    frames = [f for f in (archive, fwd) if f is not None and len(f)]
    a = pd.concat(frames, ignore_index=True) if frames else fwd.iloc[0:0]
    return (a.drop_duplicates(KEY, keep="first")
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
    fwd = turn_quantile_cols(fwd, d, row).assign(**provenance("live"))
    old = pd.read_csv(archive) if archive.exists() else None
    a = merge(old, fwd)
    archive.parent.mkdir(parents=True, exist_ok=True)
    a.round(6).to_csv(archive, index=False)
    return a


def _show(ref: str, path: str) -> str | None:
    r = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 and r.stdout.strip() else None


def backfill(ref: str, existing: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every forward.csv in the history of `ref` that `existing` does not
    hold yet, each with the turn quantiles from the daily table and log
    committed alongside it, merged into `existing` without touching its rows.
    Runs from before the job committed daily.csv keep their path without the
    quantiles, rather than borrowing a later table."""
    have = set(existing["run_time_utc"]) if existing is not None and len(existing) else set()
    shas = subprocess.run(["git", "rev-list", "--reverse", ref], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout.split()
    parts = []
    for sha in shas:
        f, d, log = (_show(sha, f"data/live/{n}") for n in ("forward.csv", "daily.csv",
                                                            "forecast.csv"))
        if f is None:
            continue
        fwd = pd.read_csv(io.StringIO(f))
        if fwd["run_time_utc"].iloc[0] in have:
            continue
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
    new = (pd.concat(parts, ignore_index=True).assign(**provenance("backfill"))
           if parts else None)
    return merge(existing, new)


def score(archive: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Join each archived row to what printed.

    realised_dev_bp   SOFR minus the top of the range on the target day, minus
                      the 60-day base stored with the forecast (held at the
                      as-of date), capped at +/-25 bp: the target the forward
                      backtest scores. Until the review of 21 Dec 2026 this
                      used the base recomputed at the target day, a different
                      forecasting problem from the one the backtest tests.
    realised_top_bp   SOFR minus the top of the range (spread_hi_bp), the
                      scale of the turn quantiles and of the chart
    realised_sofr_pct published SOFR on the target day
    sofr_err_bp       published SOFR minus the implied SOFR the row showed, bp
    naive_bp          the deviation known on the as-of date, carried forward
    naive_sofr_err_bp published SOFR minus the last SOFR known at the as-of date
    in80              realised deviation inside the 80% range
    below_q90         realised SOFR minus top at or below the turn's q90
    Rows whose date has not printed keep NaN."""
    a = archive.copy()
    a["date"] = pd.to_datetime(a["date"])
    a["as_of_date"] = pd.to_datetime(a["as_of_date"])
    d = daily.set_index("date")
    a["realised_top_bp"] = a["date"].map(d["spread_hi_bp"])
    a["realised_dev_bp"] = (a["realised_top_bp"] - a["base_bp"]).clip(-25, 25)
    sofr = (d["sofr"] if "sofr" in d else d["target_hi"] + d["spread_hi_bp"] / 100
            if "target_hi" in d else pd.Series(np.nan, index=d.index))
    a["realised_sofr_pct"] = a["date"].map(sofr)
    a["sofr_err_bp"] = 100 * (a["realised_sofr_pct"] - a["implied_sofr_pct"])
    a["naive_sofr_err_bp"] = 100 * (a["realised_sofr_pct"] - a["as_of_date"].map(sofr))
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
    """Live record by horizon bucket: n, mean absolute error of the model and
    of the naive carry-forward on the deviation, gain over naive, 80% range
    coverage, and the mean absolute error in published SOFR of the implied
    level and of the last known SOFR."""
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
                     "mae_sofr_bp": float(g["sofr_err_bp"].abs().mean()),
                     "mae_sofr_naive_bp": float(g["naive_sofr_err_bp"].abs().mean()),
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
        a = backfill(sys.argv[2], pd.read_csv(ARCHIVE) if ARCHIVE.exists() else None)
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        a.round(6).to_csv(ARCHIVE, index=False)
        print(f"backfill: {a['run_time_utc'].nunique()} runs, {len(a)} rows; wrote {ARCHIVE}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
