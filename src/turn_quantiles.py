"""Quantile forecasts of SOFR on turn days, scored against two baselines.

Run from the project root, after model_lasso.py and intervals.py:
    python src/turn_quantiles.py

Target
    SOFR minus the top of the target range, in bp (spread_hi_bp), on turn
    days: the month_end flag in daily.csv. Each turn has one type, highest
    first: year-end (year_end), quarter-end (quarter_end), month-end.

Model
    Linear quantile regression (scikit-learn QuantileRegressor, solver
    "highs", alpha=0, so no penalty) at the 50th, 90th and 95th percentiles.
    Features: a quarter-end flag and past-only scarcity state, all as
    build_dataset.py already defines them for the turn date: rrp_bn_lag1 and
    tga_bn_lag1 and base_bp (the median spread over the 60 previous days).
    TGA is taken as published when the forecast is issued (as_published):
    the Daily Treasury Statement for day x is out at 4:00 p.m. ET on x + 1,
    so a forecast issued on the morning after its origin t sees TGA up to
    t - 1, not t. Until the review of 21 Dec 2026 the backtest used TGA for t
    in 369 of 371 horizon forecasts, while the live app already used t - 1. Month-ends and quarter-ends are
    pooled with the flag; year-ends get no model.
    Walk-forward: each turn is forecast from a fit on all earlier month-end
    and quarter-end turns only, standardised on those turns only. A variant
    fits on the earlier turns within the previous 500 SOFR days.

Baselines
    (a) pooled: the existing interval method mapped to these quantiles. The
        two-stage forecast of the deviation for the turn day, plus the 50th,
        90th and 95th percentile of the last 250 walk-forward errors before
        it (as src/intervals.py does for 10 and 90), plus base_bp.
    (b) empirical: the same percentiles of all earlier turns of the same type.

Scores, by turn type, on the turns where every method has a forecast:
pinball loss for each quantile (lower is better) and coverage, the share of
turns that printed at or below the forecast quantile (target 50, 90, 95%).

Writes data/processed/turn_quantiles.csv (one row per turn and method) and
data/processed/turn_quantile_scores.csv. It also refits the model on every
month-end and quarter-end so far and writes the coefficients, in raw units,
to data/processed/turn_quantile_coefs.csv: the app evaluates them with numpy,
so it needs no scikit-learn at runtime.

Naive benchmarks, on the same turns and horizons as the calibrated scores:
    naive          SOFR minus the top of the range on the forecast date, the
                   last value known when the forecast is made
    previous turn  the same on the last turn of any type (year-ends included)
                   printed by the forecast date
turn_naive_median.csv compares the medians by mean absolute error: raw and
calibrated model medians, the median the app uses (turn_median_bias.csv),
naive and previous turn. turn_naive_ranges.csv builds a naive range, naive
plus the 5th, 10th, 50th, 90th and 95th percentiles of past naive errors at the
same horizon on turns already printed (at least 12), and scores it against the
calibrated model at 50, 90 and 95% (pinball loss and the share printing at or
below), with the naive two-sided 80% and 90% coverage alongside.

Horizon and calibration
    The app forecasts turns weeks ahead, so the model is re-scored with the
    scarcity state taken h settlement days before each turn, h = 1 (the day
    before, as above), 5, 10 and 15. A forecast made h days ahead is fitted
    only on turns whose outcome was known by then.
    Split-conformal calibration then shifts each quantile by the matching
    empirical quantile of earlier out-of-sample errors (y minus forecast) at
    the same horizon, using only turns already printed when the forecast is
    made. It needs 12 earlier errors. A conservative variant uses the
    finite-sample level ceil((n + 1) tau) / n instead of tau; with 12 to 50
    errors that pushes the 95th percentile shift to the largest error seen,
    so it is scored for comparison but not used. Raw and calibrated scores, by type and horizon, go to
    data/processed/turn_quantile_horizons.csv; the forecasts to
    turn_quantiles_horizon.csv; the full-sample coefficients and the current
    calibration shift for each horizon to turn_quantile_coefs_horizon.csv.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
sys.path.insert(0, str(ROOT / "src"))
from intervals import WINDOW as ERR_WINDOW  # noqa: E402

TAUS = (0.50, 0.90, 0.95)
QCOLS = ["q50", "q90", "q95"]
STATE = ["rrp_bn_lag1", "tga_bn_lag1", "base_bp"]
FEATURES = ["is_qe", *STATE]
# Candidate specifications. "+ last spread" adds SOFR minus the top of the
# range on the forecast date: the pressure already visible before the turn.
# Until the review of 21 Dec 2026 it was adopted for h = 1 only, after
# looking at the scores of both versions on the same turns used to report
# the result. Now the choice is part of the walk-forward (select_nested): at
# each turn, the specification with the lower calibrated pinball loss on
# turns already printed is used, and the deployed specification is that rule
# applied to every turn printed so far (DEPLOYED_SPEC, written by main()).
SPECS = {"base": FEATURES, "+ last spread": [*FEATURES, "last_spread"]}
ALL_FEATURES = [*FEATURES, "last_spread"]
MIN_SELECT = 12       # earlier calibrated forecasts needed before choosing a spec


def features_for(h: int | None) -> list[str]:
    """Inputs of the deployed model at horizon h, from turn_quantile_coefs_horizon.csv."""
    p = PROC / "turn_quantile_coefs_horizon.csv"
    if h is not None and p.exists():
        c = pd.read_csv(p)
        r = c[(c["horizon"] == h) & (c["quantile"] == "q50")]
        if len(r) and "spec" in r:
            return SPECS[r["spec"].iloc[0]]
    return FEATURES


MIN_TRAIN = 24        # earlier turns needed before the model forecasts
RECENT_DAYS = 500     # window of the recent-only variant, in SOFR days
MIN_TYPE = 8          # earlier turns of a type needed for baseline (b)


def as_published(daily: pd.DataFrame) -> pd.DataFrame:
    """daily.csv with tga_bn_lag1 (and its date) moved back one SOFR day, so
    row k carries the last TGA balance published by the morning of day k:
    the balance dated before day k - 1. ON RRP needs no shift: day t's
    operation results are out at 1:15 p.m. ET on t."""
    d = daily.sort_values("date").reset_index(drop=True).copy()
    d["tga_bn_lag1"] = d["tga_bn_lag1"].shift(1)
    d["tga_lag1_date"] = pd.to_datetime(d["tga_lag1_date"]).shift(1)
    return d


def turn_days(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.sort_values("date").reset_index(drop=True)
    d["row"] = np.arange(len(d))
    t = d[d["month_end"] == 1].copy()
    t["type"] = np.where(t["year_end"] == 1, "year-end",
                         np.where(t["quarter_end"] == 1, "quarter-end", "month-end"))
    t["is_qe"] = (t["type"] == "quarter-end").astype(float)
    t["y"] = t["spread_hi_bp"]
    return t.reset_index(drop=True)


def fit_quantiles(train: pd.DataFrame, x: pd.DataFrame,
                  features: list[str] = FEATURES) -> list[float]:
    X = train[features].to_numpy(float)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z, z = (X - mu) / sd, (x[features].to_numpy(float) - mu) / sd
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tau in TAUS:
            m = QuantileRegressor(quantile=tau, alpha=0.0, solver="highs").fit(Z, train["y"])
            out.append(float(m.predict(z)[0]))
    return list(np.maximum.accumulate(out))  # no crossing: q50 <= q90 <= q95


def final_coefs(t: pd.DataFrame, features: list[str] = FEATURES) -> pd.DataFrame:
    """Coefficients of the fit on all month-end and quarter-end turns, mapped
    back from standardised to raw units: q = intercept + sum(coef * x).
    Every column of ALL_FEATURES is written; inputs the fit does not use get 0."""
    pool = t[t["type"] != "year-end"].dropna(subset=[f for f in features if f != "is_qe"])
    X = pool[features].to_numpy(float)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tau, col in zip(TAUS, QCOLS):
            m = QuantileRegressor(quantile=tau, alpha=0.0, solver="highs").fit((X - mu) / sd, pool["y"])
            raw = m.coef_ / sd
            rows.append({"quantile": col, "intercept": float(m.intercept_ - np.sum(raw * mu)),
                         **{f: 0.0 for f in ALL_FEATURES},
                         **{f: float(c) for f, c in zip(features, raw)},
                         "n_turns": len(pool), "fit_through": pool["date"].max().date()})
    return pd.DataFrame(rows)


HORIZONS = (1, 5, 10, 15)
MIN_CAL = 12


def horizon_turns(t: pd.DataFrame, daily: pd.DataFrame, h: int) -> pd.DataFrame:
    """Month- and quarter-end turns with the state known h settlement days
    before: the build_dataset.py features of row (turn - h + 1), which use
    data up to the end of row (turn - h). made_row is the row the forecast is
    made on; made_date its date."""
    d = daily.sort_values("date").reset_index(drop=True)
    pool = t[t["type"] != "year-end"].copy()
    src = pool["row"] - h + 1
    pool = pool[src >= 0]
    src = src[src >= 0]
    pool[STATE] = d.loc[src, STATE].to_numpy()
    pool["tga_date"] = pd.to_datetime(d.loc[src, "tga_lag1_date"]).to_numpy()
    pool["made_row"] = pool["row"] - h
    pool["made_date"] = d.loc[pool["made_row"].clip(lower=0), "date"].to_numpy()
    # SOFR minus the top of the range printed on the forecast date, known
    # when the forecast is made (the same morning, 8:00 a.m. ET).
    pool["last_spread"] = d.loc[pool["made_row"].clip(lower=0), "spread_hi_bp"].to_numpy()
    pool = pool.dropna(subset=STATE)
    # Publication check: the TGA balance used must be dated before the
    # forecast origin, since day t's balance is published after the forecast.
    late = pool["tga_date"].notna() & (pool["tga_date"] >= pool["made_date"])
    assert not late.any(), f"TGA not yet published at {int(late.sum())} forecast origins"
    return pool


def walk_forward_horizon(pool: pd.DataFrame, h: int,
                         features: list[str] | None = None) -> pd.DataFrame:
    feats = features if features is not None else features_for(h)
    rows = []
    for _, r in pool.iterrows():
        train = pool[pool["row"] <= r["made_row"]]       # printed by the forecast date
        if len(train) >= MIN_TRAIN:
            q = fit_quantiles(train, r.to_frame().T, feats)
            rows.append({"date": r["date"], "type": r["type"], "horizon": h,
                         "made_date": r["made_date"], "y": r["y"],
                         **dict(zip(QCOLS, q))})
    return pd.DataFrame(rows)


def conformal_level(n: int, tau: float) -> float:
    return min(1.0, np.ceil((n + 1) * tau) / n)


def calibrate(fc: pd.DataFrame, finite_sample: bool = False, suffix: str = "_cal") -> pd.DataFrame:
    """Shift each forecast by the quantile of errors on turns printed before it."""
    fc = fc.sort_values("date").reset_index(drop=True)
    out = fc.copy()
    for c in QCOLS:
        out[c + suffix] = np.nan
    for i, r in fc.iterrows():
        past = fc[fc["date"] <= r["made_date"]]
        if len(past) < MIN_CAL:
            continue
        for c, tau in zip(QCOLS, TAUS):
            e = (past["y"] - past[c]).to_numpy()
            level = conformal_level(len(e), tau) if finite_sample else tau
            out.at[i, c + suffix] = r[c] + np.quantile(e, level)
    cal = [c + suffix for c in QCOLS]
    ok = out[cal].notna().all(axis=1)
    out.loc[ok, cal] = np.maximum.accumulate(out.loc[ok, cal].to_numpy(), axis=1)
    return out


def score_horizons(all_fc: pd.DataFrame) -> pd.DataFrame:
    """Raw and calibrated scores on the turns every horizon has calibrated."""
    have = all_fc.dropna(subset=["q50_cal"])
    common = set.intersection(*(set(g["date"]) for _, g in have.groupby("horizon")))
    f = have[have["date"].isin(common)]
    rows = []
    for typ in ("month-end", "quarter-end", "all"):
        for h, g in f.groupby("horizon"):
            g = g if typ == "all" else g[g["type"] == typ]
            for version, suffix in (("raw", ""), ("calibrated", "_cal"),
                                    ("calibrated, finite-sample", "_fs")):
                row = {"type": typ, "horizon": h, "version": version, "n": len(g),
                       "from": g["date"].min().date(), "to": g["date"].max().date()}
                for c, tau in zip(QCOLS, TAUS):
                    q = g[c + suffix].to_numpy()
                    row[f"pinball_{c}"] = pinball(g["y"].to_numpy(), q, tau)
                    row[f"cover_{c}"] = float((g["y"] <= q).mean())
                rows.append(row)
    return pd.DataFrame(rows)


def horizon_coefs(t: pd.DataFrame, daily: pd.DataFrame, specs: dict) -> pd.DataFrame:
    """Full-sample coefficients per horizon for the deployed specification,
    plus today's calibration shift: the quantile of every out-of-sample error
    of that specification at that horizon. specs[h] holds each candidate's
    calibrated walk-forward forecasts."""
    out = []
    for h in HORIZONS:
        name = deployed_spec(specs[h])
        pool = horizon_turns(t, daily, h)
        c = final_coefs(pool.assign(type=pool["type"]), SPECS[name])
        g = specs[h][name]
        for i, (col, tau) in enumerate(zip(QCOLS, TAUS)):
            e = (g["y"] - g[col]).to_numpy()
            c.loc[i, "shift"] = float(np.quantile(e, tau))
            c.loc[i, "n_errors"] = len(e)
        c.insert(0, "horizon", h)
        c.insert(1, "spec", name)
        out.append(c)
    return pd.concat(out, ignore_index=True)


def _spec_loss(fc: pd.DataFrame) -> pd.Series:
    """Per turn, the sum of calibrated pinball losses at q50, q90 and q95."""
    loss = 0.0
    for c, tau in zip(QCOLS, TAUS):
        u = fc["y"] - fc[c + "_cal"]
        loss = loss + np.maximum(tau * u, (tau - 1) * u)
    return pd.Series(np.asarray(loss, float), index=fc["date"])


def spec_forecasts(pool: pd.DataFrame, h: int) -> dict:
    """Walk-forward forecasts of every candidate specification, each calibrated
    on its own past errors (plus the finite-sample variant)."""
    return {name: calibrate(calibrate(walk_forward_horizon(pool, h, feats)),
                            finite_sample=True, suffix="_fs").assign(spec=name)
            for name, feats in SPECS.items()}


def deployed_spec(fcs: dict) -> str:
    """The rule select_nested applies, run on every turn printed so far."""
    losses = {k: _spec_loss(v).dropna() for k, v in fcs.items()}
    common = set.intersection(*(set(v.index) for v in losses.values()))
    if len(common) < MIN_SELECT:
        return "base"
    means = {k: float(v[v.index.isin(common)].mean()) for k, v in losses.items()}
    return min(SPECS, key=lambda k: (means[k], k != "base"))


def select_nested(fcs: dict) -> pd.DataFrame:
    """Nested walk-forward choice of specification. For each turn, compare the
    candidates' mean calibrated pinball loss on the turns printed by the
    forecast date (at least MIN_SELECT); use the lower one, the base model
    until there are enough. Nothing after the forecast date enters the
    choice, so the selected forecasts are out of sample, selection included."""
    losses = {k: _spec_loss(v) for k, v in fcs.items()}
    base = fcs["base"].sort_values("date").reset_index(drop=True)
    by_spec = {k: v.set_index("date") for k, v in fcs.items()}
    rows = []
    for _, r in base.iterrows():
        pick = "base"
        past = {k: v[(v.index <= r["made_date"])].dropna() for k, v in losses.items()}
        common = set.intersection(*(set(v.index) for v in past.values()))
        if len(common) >= MIN_SELECT:
            means = {k: float(v[v.index.isin(common)].mean()) for k, v in past.items()}
            pick = min(SPECS, key=lambda k: (means[k], k != "base"))
        rows.append(by_spec[pick].loc[r["date"]].to_dict() | {"date": r["date"], "spec": pick})
    return pd.DataFrame(rows)


def nested_median(hz: pd.DataFrame) -> pd.DataFrame:
    """Raw or calibrated median, chosen per turn from earlier turns only: the
    calibrated one where, on the turns of the same type and horizon printed
    by the forecast date (at least MIN_TYPE), its share at or below is closer
    to 50% than the raw one's. Until the review of 21 Dec 2026 this choice was
    made once, on the same turns it was then scored on."""
    out = hz.copy()
    out["use_cal_nested"] = False
    for (typ, h), g in out.dropna(subset=["q50_cal"]).groupby(["type", "horizon"]):
        for i, r in g.iterrows():
            past = g[g["date"] <= r["made_date"]]
            if len(past) < MIN_TYPE:
                continue
            raw = abs((past["y"] <= past["q50"]).mean() - 0.5)
            cal = abs((past["y"] <= past["q50_cal"]).mean() - 0.5)
            out.at[i, "use_cal_nested"] = bool(cal < raw)
    return out


def median_bias(scores: pd.DataFrame) -> pd.DataFrame:
    """Share of turns printing at or below the median, raw and calibrated, by
    type and horizon. The calibrated median is used only where the shift
    brings that share closer to 50% out of sample; elsewhere the raw median
    stays and the app states its bias."""
    s = scores[scores["type"].isin(["month-end", "quarter-end"])
               & scores["version"].isin(["raw", "calibrated"])]
    t = (s.pivot_table(index=["type", "horizon", "n"], columns="version", values="cover_q50")
         .reset_index().rename(columns={"raw": "at_or_below_raw",
                                        "calibrated": "at_or_below_calibrated"}))
    t["use_calibrated"] = ((t["at_or_below_calibrated"] - 0.5).abs()
                           < (t["at_or_below_raw"] - 0.5).abs())
    t["at_or_below_used"] = np.where(t["use_calibrated"], t["at_or_below_calibrated"],
                                     t["at_or_below_raw"])
    return t


NAIVE_TAUS = (0.05, 0.10, 0.50, 0.90, 0.95)


def add_naive(hz: pd.DataFrame, daily: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Naive and previous-turn values for every turn forecast."""
    spread = daily.set_index("date")["spread_hi_bp"]
    all_turns = t[["date", "y"]].dropna().sort_values("date")
    out = hz.copy()
    out["naive"] = out["made_date"].map(spread)
    prev = pd.merge_asof(out[["made_date"]].sort_values("made_date"),
                         all_turns.rename(columns={"date": "prev_date", "y": "prev_turn"}),
                         left_on="made_date", right_on="prev_date", direction="backward")
    out.loc[out.sort_values("made_date").index, "prev_turn"] = prev["prev_turn"].to_numpy()
    return out


def naive_ranges(hz: pd.DataFrame) -> pd.DataFrame:
    """Naive plus quantiles of past naive errors, per horizon, earlier turns only."""
    rows = []
    for h, g in hz.groupby("horizon"):
        g = g.sort_values("date").reset_index(drop=True)
        for i, r in g.iterrows():
            past = g[g["date"] <= r["made_date"]]
            if len(past) < MIN_CAL:
                continue
            e = (past["y"] - past["naive"]).to_numpy()
            q = r["naive"] + np.quantile(e, NAIVE_TAUS)
            rows.append({"date": r["date"], "horizon": h,
                         **{f"nq{int(round(tau * 100)):02d}": v for tau, v in zip(NAIVE_TAUS, q)}})
    return hz.merge(pd.DataFrame(rows), on=["date", "horizon"], how="left")


def premium_ranges(hz: pd.DataFrame, daily: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Historical-premium benchmark, added after the 16 Dec 2026 peer review:
    the 60-day median spread known at the forecast origin plus the 5th to 95th
    percentiles of the premium (spread minus its own 60-day median) on earlier
    turns of the same type, printed by the forecast date. Calendar only: no
    regression, no scarcity inputs. Needs MIN_TYPE earlier turns of the type."""
    d = daily.sort_values("date").reset_index(drop=True)
    pos = pd.Series(np.arange(len(d)), index=d["date"])
    base0 = d["base_bp"].to_numpy()
    past = t[t["type"] != "year-end"].dropna(subset=["base_bp", "y"]).copy()
    past["premium"] = past["y"] - past["base_bp"]
    out = hz.copy()
    for c in NAIVE_TAUS:
        out[f"pq{int(round(c * 100)):02d}"] = np.nan
    for i, r in out.iterrows():
        k = pos.get(pd.Timestamp(r["made_date"]))
        if k is None or k + 1 >= len(d) or pd.isna(base0[k + 1]):
            continue
        prem = past[(past["type"] == r["type"]) & (past["date"] <= r["made_date"])]["premium"]
        if len(prem) < MIN_TYPE:
            continue
        # base_bp of row k + 1 is the median of the 60 days up to the origin.
        q = base0[k + 1] + np.quantile(prem.to_numpy(), NAIVE_TAUS)
        for c, v in zip(NAIVE_TAUS, q):
            out.at[i, f"pq{int(round(c * 100)):02d}"] = v
    return out


def paired_q90(hz: pd.DataFrame, n_boot: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Paired p90 pinball-loss differences, model minus each benchmark, one
    value per turn, on the naive_scores sample. 95% interval from a bootstrap
    over turns (each turn is one draw). Negative means the model loses less."""
    f = _common(hz)
    rng = np.random.default_rng(seed)
    loss = lambda y, q: np.maximum(0.9 * (y - q), -0.1 * (y - q))  # noqa: E731
    rows = []
    for typ in ("month-end", "quarter-end"):
        for h, g in f[f["type"] == typ].groupby("horizon"):
            y = g["y"].to_numpy()
            lm = loss(y, g["q90_cal"].to_numpy())
            for bench, col in (("naive range", "nq90"), ("historical premium", "pq90")):
                dlt = lm - loss(y, g[col].to_numpy())
                boot = rng.choice(dlt, (n_boot, len(dlt))).mean(1)
                rows.append({"type": typ, "horizon": h, "benchmark": bench, "n": len(dlt),
                             "mean_diff": float(dlt.mean()),
                             "ci_lo": float(np.quantile(boot, 0.025)),
                             "ci_hi": float(np.quantile(boot, 0.975)),
                             "model_better_turns": int((dlt < 0).sum()),
                             "bench_better_turns": int((dlt > 0).sum())})
    return pd.DataFrame(rows)


ABLATION = {
    "calendar only": ["is_qe"],
    "+ 60-day median": ["is_qe", "base_bp"],
    "+ ON RRP and TGA": FEATURES,
}


def ablation(t: pd.DataFrame, daily: pd.DataFrame, sample: pd.DataFrame,
             nested: pd.DataFrame) -> pd.DataFrame:
    """Which inputs earn their place: the same walk-forward and calibration
    as the app's model, adding one block of inputs at a time, scored on the
    naive_scores sample by p90 pinball loss and coverage. The last rows are
    the app's evaluation, the nested choice between the last two steps;
    raw rows show calibration."""
    rows = []
    for h in HORIZONS:
        pool = horizon_turns(t, daily, h)
        steps = {**ABLATION, "+ last spread": SPECS["+ last spread"]}
        keep = sample[sample["horizon"] == h][["date"]]
        fcs = {name: calibrate(walk_forward_horizon(pool, h, feats)) for name, feats in steps.items()}
        fcs["nested selection (app evaluation)"] = nested[nested["horizon"] == h]
        for name, fc in fcs.items():
            fc = fc.merge(keep, on="date")
            for typ in ("month-end", "quarter-end"):
                g = fc[fc["type"] == typ]
                y = g["y"].to_numpy()
                for version, col in (("raw", "q90"), ("calibrated", "q90_cal")):
                    if version == "raw" and not name.startswith("nested"):
                        continue
                    rows.append({"type": typ, "horizon": h, "inputs": name, "version": version,
                                 "n": len(g), "pinball_q90": pinball(y, g[col].to_numpy(), 0.9),
                                 "at_or_below_q90": float((y <= g[col]).mean())})
    return pd.DataFrame(rows)


def _common(hz: pd.DataFrame) -> pd.DataFrame:
    f = hz.dropna(subset=["q50_cal", "nq50", "naive", "prev_turn"])
    common = set.intersection(*(set(g["date"]) for _, g in f.groupby("horizon")))
    return f[f["date"].isin(common)].copy()


def naive_scores(hz: pd.DataFrame):
    f = _common(nested_median(hz))
    f["q50_used"] = np.where(f["use_cal_nested"], f["q50_cal"], f["q50"])
    med, rng = [], []
    for typ in ("month-end", "quarter-end", "all"):
        for h, g in f.groupby("horizon"):
            g = g if typ == "all" else g[g["type"] == typ]
            y = g["y"].to_numpy()
            mae = lambda c: float(np.mean(np.abs(y - g[c].to_numpy())))  # noqa: E731
            med.append({"type": typ, "horizon": h, "n": len(g),
                        "mae_model_raw_bp": mae("q50"), "mae_model_cal_bp": mae("q50_cal"),
                        "mae_model_used_bp": mae("q50_used"), "mae_naive_bp": mae("naive"),
                        "mae_prev_turn_bp": mae("prev_turn")})
            methods = [("calibrated model", ("q50_cal", "q90_cal", "q95_cal")),
                       ("naive range", ("nq50", "nq90", "nq95"))]
            if "pq90" in g:
                methods.append(("historical premium", ("pq50", "pq90", "pq95")))
            for method, cols in methods:
                row = {"type": typ, "horizon": h, "method": method, "n": len(g),
                       "from": g["date"].min().date()}
                for c, tau in zip(cols, TAUS):
                    k = int(round(tau * 100))
                    row[f"pinball_q{k}"] = pinball(y, g[c].to_numpy(), tau)
                    row[f"at_or_below_q{k}"] = float((y <= g[c]).mean())
                if method != "calibrated model":
                    p = cols[0][0]   # "n" or "p"
                    row["cover80_two_sided"] = float(((y >= g[f"{p}q10"]) & (y <= g[f"{p}q90"])).mean())
                    row["cover90_two_sided"] = float(((y >= g[f"{p}q05"]) & (y <= g[f"{p}q95"])).mean())
                rng.append(row)
    return pd.DataFrame(med), pd.DataFrame(rng)


def walk_forward(t: pd.DataFrame) -> pd.DataFrame:
    """Model forecasts for every month-end and quarter-end, both variants."""
    pool = t[t["type"] != "year-end"].dropna(subset=STATE)
    rows = []
    for i, r in pool.iterrows():
        earlier = pool[pool["date"] < r["date"]]
        recent = earlier[earlier["row"] >= r["row"] - RECENT_DAYS]
        for method, train in (("model, all turns", earlier), ("model, last 500 days", recent)):
            if len(train) >= MIN_TRAIN or (method.endswith("days") and len(train) >= 12):
                q = fit_quantiles(train, r.to_frame().T)
                rows.append({"date": r["date"], "type": r["type"], "method": method,
                             "n_train": len(train), **dict(zip(QCOLS, q))})
    return pd.DataFrame(rows)


def baseline_empirical(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in t[t["type"] != "year-end"].iterrows():
        past = t[(t["date"] < r["date"]) & (t["type"] == r["type"])]["y"].dropna()
        if len(past) >= MIN_TYPE:
            rows.append({"date": r["date"], "type": r["type"], "method": "empirical, same type",
                         "n_train": len(past), **dict(zip(QCOLS, np.quantile(past, TAUS)))})
    return pd.DataFrame(rows)


def baseline_pooled(t: pd.DataFrame, oos: pd.DataFrame) -> pd.DataFrame:
    o = oos.sort_values("date").reset_index(drop=True)
    err = (o["y"] - o["two_stage"]).to_numpy(float)
    pos = {d: i for i, d in enumerate(o["date"])}
    rows = []
    for _, r in t[t["type"] != "year-end"].iterrows():
        i = pos.get(r["date"])
        if i is None or i < ERR_WINDOW or pd.isna(r["base_bp"]):
            continue
        e = err[i - ERR_WINDOW:i]               # errors of earlier targets only
        q = r["base_bp"] + o.at[i, "two_stage"] + np.quantile(e, TAUS)
        rows.append({"date": r["date"], "type": r["type"], "method": "pooled 80% method",
                     "n_train": ERR_WINDOW, **dict(zip(QCOLS, q))})
    return pd.DataFrame(rows)


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> float:
    u = y - q
    return float(np.mean(np.maximum(tau * u, (tau - 1) * u)))


def score(fc: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    f = fc.merge(t[["date", "y"]], on="date")
    common = set.intersection(*(set(g["date"]) for _, g in f.groupby("method")))
    f = f[f["date"].isin(common)]
    rows = []
    for typ in ("month-end", "quarter-end", "all"):
        for method, g in f.groupby("method", sort=False):
            g = g if typ == "all" else g[g["type"] == typ]
            row = {"type": typ, "method": method, "n": len(g),
                   "from": g["date"].min().date(), "to": g["date"].max().date()}
            for c, tau in zip(QCOLS, TAUS):
                row[f"pinball_{c}"] = pinball(g["y"].to_numpy(), g[c].to_numpy(), tau)
                row[f"cover_{c}"] = float((g["y"] <= g[c]).mean())
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    daily = as_published(pd.read_csv(PROC / "daily.csv", parse_dates=["date"]))
    oos = pd.read_csv(PROC / "oos_predictions.csv", parse_dates=["date"])
    t = turn_days(daily)

    # No look-ahead: every state variable is dated strictly before the turn,
    # and base_bp is built from earlier days only (build_dataset.py).
    assert (t["rrp_lag1_date"].isna() | (pd.to_datetime(t["rrp_lag1_date"]) < t["date"])).all()
    assert (t["tga_lag1_date"].isna() | (pd.to_datetime(t["tga_lag1_date"]) < t["date"])).all()

    fc = pd.concat([walk_forward(t), baseline_pooled(t, oos), baseline_empirical(t)],
                   ignore_index=True)
    fc = fc.merge(t[["date", "y"]], on="date").sort_values(["date", "method"])
    fc.to_csv(PROC / "turn_quantiles.csv", index=False)
    sc = score(fc.drop(columns="y"), t)
    sc.to_csv(PROC / "turn_quantile_scores.csv", index=False)
    final_coefs(t).to_csv(PROC / "turn_quantile_coefs.csv", index=False)

    specs = {h: spec_forecasts(horizon_turns(t, daily, h), h) for h in HORIZONS}
    hz = pd.concat([select_nested(specs[h]) for h in HORIZONS], ignore_index=True)
    hz.to_csv(PROC / "turn_quantiles_horizon.csv", index=False)
    hs = score_horizons(hz)
    hs.to_csv(PROC / "turn_quantile_horizons.csv", index=False)
    hc = horizon_coefs(t, daily, specs)
    hc.to_csv(PROC / "turn_quantile_coefs_horizon.csv", index=False)
    mb = median_bias(hs)
    mb.to_csv(PROC / "turn_median_bias.csv", index=False)
    nz = premium_ranges(naive_ranges(add_naive(hz, daily, t)), daily, t)
    nmed, nrng = naive_scores(nz)
    nmed.to_csv(PROC / "turn_naive_median.csv", index=False)
    nrng.to_csv(PROC / "turn_naive_ranges.csv", index=False)
    pq = paired_q90(nz)
    pq.to_csv(PROC / "turn_paired_q90.csv", index=False)
    ab = ablation(t, daily, _common(nz), hz)
    ab.to_csv(PROC / "turn_ablation.csv", index=False)

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(sc.round(3).to_string(index=False))
    ye = t[t["type"] == "year-end"]
    print(f"\nyear-ends: n = {len(ye)} ({', '.join(str(d.year) for d in ye['date'])}); no model")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print("\nby horizon, raw and calibrated:")
        print(hs.round(3).to_string(index=False))
        print("\nshare of turns at or below the median:")
        print(mb.round(3).to_string(index=False))
        print("\nturn medians against naive and previous turn (MAE, bp):")
        print(nmed.round(2).to_string(index=False))
        print("\ncalibrated model against the naive range and the historical premium:")
        print(nrng.round(3).to_string(index=False))
        print("\npaired p90 pinball difference, model minus benchmark (bp):")
        print(pq.round(3).to_string(index=False))
        print("\nspecification used, by horizon (deployed; nested share of turns):")
        for h in HORIZONS:
            g = hz[hz["horizon"] == h]
            print(f"  h={h:2d}  deployed {hc[hc['horizon'] == h]['spec'].iloc[0]:<14}"
                  f"  nested: {g['spec'].value_counts().to_dict()}")
        print("\nablation, p90 pinball and coverage:")
        print(ab.round(3).to_string(index=False))
    print(f"wrote {PROC / 'turn_quantiles.csv'} and turn_quantile_scores.csv, "
          "turn_quantiles_horizon.csv, turn_quantile_horizons.csv, "
          "turn_quantile_coefs_horizon.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
