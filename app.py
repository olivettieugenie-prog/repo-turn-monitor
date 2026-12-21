"""Repo turn monitor: what the next repo turn will cost.

Streamlit app for the Machine Learning with R project (emlyon, 1BLAML).
Reads the precomputed files in data/processed so the page loads without
refitting anything.

Design and language. The colour scheme comes from src/design.py, which holds
four validated options; pick one with the REPO_DESIGN environment variable or
by editing ACTIVE there, then run `python src/design.py <name>` to regenerate
.streamlit/config.toml. Light and dark palettes are both declared, so the
viewer switches theme through Streamlit's own Settings menu and the charts
follow via st.context.theme. There is no custom theme toggle because
Streamlit has no API to set its own theme at runtime, and faking it with
injected CSS leaves the page header in the wrong colours.

Every user-facing string lives in src/i18n.py, keyed by language. The
English/French switch at the top right stores its choice in
st.session_state["lang"]; numbers go through i18n.num so French gets a decimal
comma and narrow no-break spaces. Altair's own axis tick labels (dates and
numbers) stay in Vega's default English format: st.altair_chart exposes no
locale setting, and the only alternative is rewriting every label by
expression. Axis titles, tooltips and in-chart labels are translated.

Layout. Three pages in the top navigation (st.navigation); each visit runs
only its own page. Forecast answers "what will the next print and the next
turn cost": the answer column, the forward chart, turn cards and the
term-or-roll calculator. Track record answers "can I trust it": the live log
scored in published SOFR and in the model's own target, how one turn's
forecast moved run after run, and the record by horizon. Research holds the
backtests, opening on the turn benchmark table.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import html
import os
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

# Streamlit Cloud pulls a new commit and reruns app.py, but the modules under
# src/ stay cached in sys.modules from the first run. A new string key in
# i18n.py was then missing and the Forecast page raised KeyError (10 Dec 2026).
# When any src/ file is newer than the last reload, reload them all, in
# dependency order, before the imports below pick them up.
import importlib  # noqa: E402
import time  # noqa: E402

_SRC = Path(__file__).resolve().parent / "src"
_LOCAL = ("i18n", "design", "market_calendar", "desk", "dashboard", "roll_cost",
          "archive", "live_feed", "analogs", "backtest_carry")
_loaded = [sys.modules[m] for m in _LOCAL if m in sys.modules]
if _loaded and max(p.stat().st_mtime for p in _SRC.glob("*.py")) > min(
        getattr(m, "_reloaded_at", 0) for m in _loaded):
    for _m in _loaded:
        importlib.reload(_m)
        _m._reloaded_at = time.time()
from design import DESIGNS, active_name  # noqa: E402
from i18n import LANG_NAMES, LANGS, STRINGS, date_short, num  # noqa: E402
import analogs  # noqa: E402
import archive  # noqa: E402
from backtest_carry import run_rule  # noqa: E402
import dashboard  # noqa: E402
import desk  # noqa: E402
import market_calendar  # noqa: E402
import roll_cost  # noqa: E402
import live_feed  # noqa: E402

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"

DESIGN = DESIGNS[active_name()]


def theme_mode() -> str:
    """light or dark, as the viewer's browser and Streamlit settled it."""
    try:
        t = st.context.theme
        return getattr(t, "type", None) or "light"
    except Exception:
        return "light"


MODE = theme_mode()
C = DESIGN[MODE]
BLUE, ORANGE, RED = C["blue"], C["orange"], C["red"]
INK, MUTED, GRID, BAND = C["ink"], C["muted"], C["grid"], C["band"]
FONT = DESIGN["body_font"]
HEAD = DESIGN["head_font"]

if st.session_state.get("lang") not in LANGS:
    st.session_state["lang"] = "en"
LANG = st.session_state["lang"]
T = STRINGS[LANG]
BP = T["bp"]


def n(x: float, dec: int = 0, sign: bool = False) -> str:
    return num(x, dec, LANG, sign)


def fmt_col(s: pd.Series, dec: int, sign: bool = False) -> pd.Series:
    return s.map(lambda x: n(x, dec, sign))


def date_col(s: pd.Series) -> pd.Series:
    return s.map(lambda t: date_short(t, LANG))


st.set_page_config(page_title=T["page_title"], layout="wide")

# One scoped stylesheet (src/style.css) for density, the sticky section links
# and the market strip; its colours are CSS variables from the active palette.
st.html(dashboard.stylesheet(C))


@st.cache_data
def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    daily = pd.read_csv(PROC / "daily.csv", parse_dates=["date"])
    oos = pd.read_csv(PROC / "oos_predictions.csv", parse_dates=["date"])
    carry = pd.read_csv(PROC / "carry_backtest.csv", parse_dates=["date"])
    return daily, oos, carry


@st.cache_data
def load_turn_value() -> pd.DataFrame:
    return pd.read_csv(PROC / "turn_value_summary.csv")


def style(chart: alt.Chart) -> alt.Chart:
    return (chart
            .configure_view(strokeWidth=0)
            .configure(background="transparent")
            .configure_axis(labelFont=FONT, titleFont=FONT, labelColor=MUTED,
                            titleColor=MUTED, gridColor=GRID, domainColor=GRID,
                            tickColor=GRID, labelFontSize=11, titleFontSize=11)
            .configure_legend(labelFont=FONT, titleFont=FONT, labelColor=INK,
                              titleColor=MUTED, labelFontSize=11, titleFontSize=11)
            .configure_title(font=FONT, color=INK, fontSize=12, anchor="start"))


def r2(y, p, base) -> float:
    y, p, base = np.asarray(y), np.asarray(p), np.asarray(base)
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - base) ** 2))


# daily_bt is main's frozen backtest snapshot (data/processed), kept for the
# backtest panels. daily is the table the job rebuilt on its last run, for
# everything shown as current: header, strip, charts, analogs, turns.
daily_bt, oos, carry = load()


def carry_rules(carry: pd.DataFrame, cost_bp: float = 0.0) -> list[float]:
    """Net bp of always lend, known only, AR(1), two-stage LASSO and perfect
    foresight, scored by backtest_carry.run_rule on carry_backtest.csv."""
    actual = carry["carry_bp"].to_numpy(float)
    preds = (np.full(len(carry), 1e9), carry["carry_known_bp"], carry["carry_ar1"],
             carry["carry_ts"], actual)
    return [float(run_rule(np.asarray(p, float), actual, cost_bp)["net_bp"]) for p in preds]


@st.cache_data(ttl=3600, show_spinner=False)
def load_daily(url: str, local: str) -> tuple[pd.DataFrame, str]:
    return live_feed.load_daily(url, Path(local))


daily, DAILY_SOURCE = load_daily(os.environ.get("REPO_DAILY_URL", live_feed.DAILY_URL),
                                 os.environ.get("REPO_DAILY_LOCAL", str(live_feed.DAILY_LOCAL)))


@st.cache_data(ttl=3600, show_spinner=False)
def load_live(url: str, local: str) -> tuple[pd.DataFrame | None, str]:
    return live_feed.load(url, Path(local))


def today() -> pd.Timestamp:
    return pd.Timestamp(os.environ.get("REPO_TODAY") or desk.today_et())


LIVE, LIVE_SOURCE = load_live(os.environ.get("REPO_LIVE_URL", live_feed.RAW_URL),
                              os.environ.get("REPO_LIVE_LOCAL", str(live_feed.LOCAL)))
LIVE_ALL = LIVE    # every run, for the timing score (first forecast per target)
LIVE = live_feed.latest_per_target(LIVE) if LIVE is not None else None
LIVE_ROW = LIVE.iloc[-1] if LIVE is not None else None


@st.cache_data(ttl=3600, show_spinner=False)
def load_forward(url: str, local: str) -> tuple[pd.DataFrame | None, str]:
    return live_feed.load_forward(url, Path(local))


FWD, FWD_SOURCE = load_forward(os.environ.get("REPO_FORWARD_URL", live_feed.FORWARD_URL),
                               os.environ.get("REPO_FORWARD_LOCAL", str(live_feed.FORWARD_LOCAL)))


@st.cache_data(ttl=3600, show_spinner=False)
def load_archive(url: str, local: str) -> tuple[pd.DataFrame | None, str]:
    return live_feed.load_archive(url, Path(local))


ARCH, ARCH_SOURCE = load_archive(os.environ.get("REPO_ARCHIVE_URL", live_feed.ARCHIVE_URL),
                                 os.environ.get("REPO_ARCHIVE_LOCAL", str(live_feed.ARCHIVE_LOCAL)))
ARCH_SCORED = archive.score(ARCH, daily) if ARCH is not None else None
SRF_RATES = pd.read_csv(ROOT / "data" / "srf_rates.csv", parse_dates=["effective_date"])
@st.cache_data(ttl=3600, show_spinner=False)
def load_srf(url: str, local: str) -> tuple[pd.DataFrame, str]:
    return live_feed.load_srf(url, Path(local))


SRF_TAKE, SRF_SOURCE = load_srf(os.environ.get("REPO_SRF_URL", live_feed.SRF_URL),
                                os.environ.get("REPO_SRF_LOCAL", str(live_feed.SRF_LOCAL)))

# ------------------------------------------------------------------ header
TILES = dashboard.strip_tiles(daily, LIVE_ROW, SRF_RATES, SRF_TAKE)
# Each balance keeps its own date: TGA usually lags ON RRP by a day.
TILE_DATE = {t["key"]: t["date"] for t in TILES}
head, switch = st.columns([5, 1], vertical_alignment="center")
with switch, st.container(horizontal=True, horizontal_alignment="right"):
    st.segmented_control(T["lang_label"], LANGS, format_func=LANG_NAMES.get,
                         key="lang", required=True, label_visibility="collapsed")
with head, st.container(key="page_head"):
    st.title(T["title"])
    asof = dict(rates=desk.long_date(daily["date"].max(), LANG),
                rrp=desk.long_date(TILE_DATE["rrp"], LANG),
                tga=desk.long_date(TILE_DATE["tga"], LANG))
    # One status line under the title, with a dot that says whether the next
    # run is still on time (reference site's "site updated" line): the dates
    # first, then when they should next move.
    parts = [T["hdr_asof"].format(run=desk.run_time_et(LIVE_ROW["run_time_utc"], LANG),
                                  target=desk.long_date(LIVE_ROW["target_date"], LANG), **asof)
             if LIVE_ROW is not None else T["hdr_asof_nolive"].format(**asof)]
    late = False
    if LIVE_ROW is not None:
        parts.append(desk.next_update_line(LIVE_ROW["run_time_utc"], LANG))
        late = pd.Timestamp.now(tz="UTC") > desk.next_run_utc(LIVE_ROW["run_time_utc"])
    st.html(dashboard.status_line_html(" · ".join(parts), late))

# ---------------------------------------------------------------- desk row
STATE = roll_cost.build_state(daily, LIVE_ROW, oos)
# Calibrated turn quantiles, one fit per forecast horizon, and their
# walk-forward record at each horizon (src/turn_quantiles.py).
COEFS = pd.read_csv(PROC / "turn_quantile_coefs_horizon.csv")
TSCORE = (pd.read_csv(PROC / "turn_quantile_horizons.csv")
          .query("version == 'calibrated'").set_index(["type", "horizon"]))
# Where the conformal shift does not bring the median closer to 50% out of
# sample, the raw median is kept and its bias is stated next to the table.
POLICY = roll_cost.median_policy()


def signed_style(v: str) -> str:
    """Colour for a signed, formatted number; the sign stays in the text."""
    v = str(v).strip()
    if v.startswith("+"):
        return f"color: {C['blue']}"
    if v.startswith("-") or v.startswith("\u2212"):
        return f"color: {C['red']}"
    return ""


# Every table on the page goes through show_table, which renders the formatted
# view and registers the raw numbers for the CSV downloads in the footer.
TABLES: dict[str, pd.DataFrame] = {"dl_strip": pd.DataFrame(
    [{"series": t["key"], "value": (f"{t['value'][0]}-{t['value'][1]}" if t["kind"] == "range"
                                    else t["value"]),
      "change": t["change"], "unit_change": "bn" if t["kind"] == "bn" else "bp",
      "date": pd.Timestamp(t["date"]).date()} for t in TILES])}


def _mix(a: str, b: str, t: float) -> str:
    """Hex colour t of the way from a to b."""
    pa = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    pb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(pa, pb))


def shade_style(values: pd.Series) -> list[str]:
    """Background by size for an error column, from the surface to the grid
    colour: the larger the miss, the darker the cell (reference site's
    tables). Grey only, so the signed colour of the text still reads."""
    x = pd.to_numeric(values.astype(str).str.replace("\u2212", "-").str.replace(",", "."),
                      errors="coerce").abs()
    top = x.max() if x.notna().any() and x.max() > 0 else 1.0
    return [f"background-color: {_mix(C['surface'], GRID, 0.9 * min(v / top, 1))}" if v == v else ""
            for v in x]


def show_table(key: str, view: pd.DataFrame, raw: pd.DataFrame, signed=(), shade=(), **kw) -> None:
    TABLES[key] = raw
    styled = view.style.map(signed_style, subset=list(signed)) if signed else view
    if shade:
        styled = (styled if signed else view.style).apply(shade_style, subset=list(shade))
    st.dataframe(styled, hide_index=True, width="stretch", row_height=kw.pop("row_height", 28),
                 **kw)


CONTEXT_DAYS = 5   # beyond this the forward path's gain over AR(1) is about zero


def forward_panel() -> None:
    """The next 20 settlement days against the top of the target range.

    Turn days carry the calibrated turn quantiles at the matching horizon
    (median dot, 90th percentile tick, bar to the 95th): the pooled 80% range
    covers only 56 to 63% of turns in forward_backtest.csv. Ordinary days are
    a muted context line from the AR decay, faded beyond five days where the
    model's gain over AR(1) is about zero.

    A toolbar (which run, turn ranges on or off),
    legend chips above the chart, a hover rule, and a table under the chart.
    An earlier run from the archive shows its path with the prints so far."""
    with st.container(border=True, key="fwd_panel"):
        st.subheader(T["fwd_title"], anchor="forward")
        if FWD is None:
            st.info(T["fwd_none"])
            return
        # Latest run only, turn ranges always on: scoring earlier runs is
        # Track record's job (turn chart and live record by horizon).
        latest, show_ranges = True, True
        f = FWD.copy()
        f["lab"] = f["date"].map(lambda x: f"{x.day} {T['months'][x.month - 1]}")
        f["kind"] = f["kind"].fillna("")
        f["mark"] = f["kind"].map({"month-end": "M", "quarter-end": "Q", "year-end": "Y", "": ""})
        f["date_s"] = date_col(f["date"])
        # Everything on one axis: SOFR minus the top of the range, bp. The
        # ordinary path is a deviation from the 60-day median, so add it back.
        f["y"] = f["base_bp"] + f["forecast_bp"]
        f["y_s"] = fmt_col(f["y"], 1, sign=True)
        f["faded"] = (f["h"] > CONTEXT_DAYS).astype(int)
        f["cat"] = np.where(f["kind"] != "", T["fwd_turnq"], T["fwd_ctx"])
        f["real"] = f["date"].map(daily.set_index("date")["spread_hi_bp"])
        turns = []
        for _, r in f[f["kind"].isin(["month-end", "quarter-end"])].iterrows():
            if latest:
                left_r = roll_cost.days_until(STATE, r["date"])
                if not roll_cost.tested(left_r):
                    continue   # beyond the tested horizons: no turn line
                q = roll_cost.turn_quantiles(COEFS, r["kind"], STATE.scarcity, STATE.base_bp,
                                             left_r, POLICY)
            elif pd.notna(r.get("q90_bp", np.nan)):
                q = {"q50": r["q50_bp"], "q90": r["q90_bp"], "q95": r["q95_bp"],
                     "horizon": int(r["turn_horizon"])}
            else:
                continue
            key = (r["kind"], q["horizon"])
            sc = TSCORE.loc[key] if key in TSCORE.index else pd.Series(
                {"cover_q50": np.nan, "cover_q90": np.nan, "cover_q95": np.nan})
            turns.append({"lab": r["lab"], "date_s": r["date_s"], "h": r["h"], "mark": r["mark"],
                          "q50": q["q50"], "q90": q["q90"], "q95": q["q95"],
                          "q_s": " / ".join(n(q[k], 1, sign=True) for k in ("q50", "q90", "q95")),
                          "hz": q["horizon"],
                          "cov_s": "/".join(n(100 * sc[c], 0) for c in
                                            ("cover_q50", "cover_q90", "cover_q95")) + " %",
                          "cat": T["fwd_turnq"]})
        tq = pd.DataFrame(turns)
        if latest:
            TABLES["dl_forward"] = FWD.assign(
                sofr_minus_top_bp=f["y"], context_only=(f["kind"] == "").astype(int),
                faded=f["faded"]).merge(
                tq[["h", "q50", "q90", "q95", "hz"]].rename(columns={"hz": "turn_horizon"})
                if len(tq) else pd.DataFrame(columns=["h"]), on="h", how="left")

        # One reference on the page: SOFR in percent. Everything above is in
        # bp against the top of the range; the top itself is the grey line.
        TH = STATE.target_hi
        pct = lambda v: TH + v / 100  # noqa: E731
        f["y"] = pct(f["y"])
        f["y_s"] = fmt_col(f["y"], 3) + "\u00a0%"
        f["real"] = pct(f["real"])
        if len(tq):
            for c in ("q50", "q90", "q95"):
                tq[c] = pct(tq[c])
            tq["q_s"] = [" / ".join(n(r[c], 3) for c in ("q50", "q90", "q95")) + "\u00a0%"
                         for _, r in tq.iterrows()]
        order = f["lab"].tolist()
        x = alt.X("lab:N", sort=order, title=None,
                  axis=alt.Axis(labelAngle=0, labelOverlap="parity", labelPadding=6))
        y = alt.Y("y:Q", title=T["lc_y"], scale=alt.Scale(zero=False, nice=True))
        col = alt.Color("cat:N", title=None, legend=None,
                        scale=alt.Scale(domain=[T["fwd_ctx"], T["fwd_turnq"]], range=[MUTED, RED]))
        tt_ctx = [alt.Tooltip("date_s:N", title=T["tt_date"]), alt.Tooltip("h:Q", title=T["tt_h"]),
                  alt.Tooltip("y_s:N", title=T["lc_y"]), alt.Tooltip("cat:N", title=T["tt_status"])]
        ctx = f[f["kind"] == ""]
        line = (alt.Chart(ctx).mark_line(strokeWidth=1.5, strokeDash=[4, 3], color=MUTED)
                .encode(x=x, y=y, opacity=alt.value(0.7)))
        dots = (alt.Chart(ctx).mark_point(filled=True, size=40)
                .encode(x=x, y=y, color=col, tooltip=tt_ctx,
                        opacity=alt.condition("datum.faded == 1", alt.value(0.3), alt.value(0.9))))
        # Hover: a vertical rule on the nearest day, as on the reference
        # site's charts, so the eye can drop to the axis and the table.
        hover = alt.selection_point(on="pointerover", nearest=True, fields=["lab"], empty=False,
                                    clear="pointerout")
        rule = (alt.Chart(f).mark_rule(color=MUTED, strokeWidth=1)
                .encode(x=x, opacity=alt.condition(hover, alt.value(0.6), alt.value(0)))
                .add_params(hover))
        layers = rule + line + dots
        legend = [(T["fwd_top_leg"], MUTED, "line"), (T["fwd_ctx"], MUTED, "dash")]
        if len(tq):
            tt_turn = [alt.Tooltip("date_s:N", title=T["tt_date"]), alt.Tooltip("h:Q", title=T["tt_h"]),
                       alt.Tooltip("q_s:N", title=T["fwd_q_tt"]), alt.Tooltip("hz:Q", title=T["c_h"]),
                       alt.Tooltip("cov_s:N", title=T["tt_cov"])]
            med = (alt.Chart(tq).mark_point(filled=True, size=80)
                   .encode(x=x, y="q50:Q", color=col, tooltip=tt_turn))
            lab = (alt.Chart(tq).mark_text(dy=-10, font=FONT, fontSize=11, fontWeight="bold", color=RED)
                   .encode(x=x, y=alt.Y("q95:Q" if show_ranges else "q50:Q"), text="mark:N"))
            if show_ranges:
                bar = (alt.Chart(tq).mark_rule(strokeWidth=6, opacity=0.35, color=RED)
                       .encode(x=x, y=alt.Y("q50:Q"), y2="q95:Q", tooltip=tt_turn))
                tick = (alt.Chart(tq).mark_tick(thickness=2, size=16, color=RED)
                        .encode(x=x, y="q90:Q", tooltip=tt_turn))
                layers = layers + bar + tick
            layers = layers + med + lab
            legend.append((T["fwd_turnq"], RED, "dot"))
        # The year-end has no model, so it shows history, re-based as the
        # hero card quotes it: today's 60-day median plus the premium of the
        # last three year-ends over theirs (median, with the range in the
        # tooltip), as a hollow marker so it does not read as a forecast.
        ye = f[f["kind"] == "year-end"].copy()
        ye_med = None
        if len(ye):
            last3 = roll_cost.year_end_history(daily)["premium_bp"].dropna().iloc[-3:] + STATE.base_bp
            ye_med = float(pct(last3.median()))
            ye["y"] = ye_med
            ye["q_s"] = (n(pct(last3.median()), 2) + " % (" + n(pct(last3.min()), 2)
                         + " / " + n(pct(last3.max()), 2) + " %)")
            tt_ye = [alt.Tooltip("date_s:N", title=T["tt_date"]), alt.Tooltip("h:Q", title=T["tt_h"]),
                     alt.Tooltip("q_s:N", title=T["fwd_ye_tt"])]
            layers = layers + (alt.Chart(ye).mark_point(shape="diamond", size=90, filled=False,
                                                        strokeWidth=2, color=RED)
                               .encode(x=x, y="y:Q", tooltip=tt_ye))
            layers = layers + (alt.Chart(ye).mark_text(dy=-12, font=FONT, fontSize=11,
                                                       fontWeight="bold", color=RED)
                               .encode(x=x, y="y:Q", text="mark:N"))
            legend.append((T["fwd_ye_leg"], RED, "diamond"))
        # Prints so far, for an earlier run: a solid ink line, the reference
        # site's "market" line.
        printed = f.dropna(subset=["real"])
        if len(printed):
            printed = printed.assign(real_s=fmt_col(printed["real"], 3))
            tt_real = [alt.Tooltip("date_s:N", title=T["tt_date"]),
                       alt.Tooltip("real_s:N", title=T["fwd_printed"])]
            layers = layers + (alt.Chart(printed).mark_line(strokeWidth=2, color=INK, point=True)
                               .encode(x=x, y="real:Q", tooltip=tt_real))
            legend.append((T["fwd_printed"], INK, "line"))
        top = alt.Chart(pd.DataFrame({"y": [TH]})).mark_rule(color=MUTED, strokeWidth=1).encode(y="y:Q")
        st.html(dashboard.legend_html(legend, T["fwd_title"]))
        st.altair_chart(style((top + layers).properties(height=330)), width="stretch")


def forward_caption() -> None:
    """How the forward chart is built (turn quantiles, faded context days),
    shown in Research beside the turns table."""
    sc = pd.read_csv(PROC / "forward_backtest.csv")
    turn = sc[sc["days"] == "turn days"]
    other = sc[sc["days"] == "other days"].set_index("h")["r2_vs_ar1"]
    held = desk.long_date(LIVE_ROW["tga_date"], LANG) if LIVE_ROW is not None else "—"
    st.caption(T["fwd_caption"].format(
        tmin=n(100 * turn["coverage80"].min(), 0), tmax=n(100 * turn["coverage80"].max(), 0),
        r1=n(other[1], 3, sign=True), r5=n(other[5], 3, sign=True),
        r10=n(other[10], 3, sign=True), days=CONTEXT_DAYS, date=held))


LEVELS = ("high", "medium", "low")


def level_label(v) -> str:
    return T[f"conf_{v}"] if v in LEVELS else "—"


def hero_column() -> None:
    """The answer first, stacked in a narrow column beside the forward
    calendar: the next print, the live record with its error against naive,
    and the next turn. No confidence label here: src/confidence.py finds it
    adds nothing on turn days since 2024, and turns are what this page is for."""
    with st.container(border=True, key="hero_print"):
        if LIVE_ROW is not None:
            r = LIVE_ROW
            st.metric(T["hero_print_label"].format(date=desk.long_date(r["target_date"], LANG)),
                      f"{n(r['implied_sofr_pct'], 2)}\u00a0%")
            st.caption(T["hero_print_cap"].format(dev=n(r["forecast_bp"], 1, sign=True),
                                                  lo=n(r["implied_sofr_lo_pct"], 2),
                                                  hi=n(r["implied_sofr_hi_pct"], 2)))
            # SOFR for the target is out at 8:00 a.m. ET the next business day:
            # after that this card shows a forecast of a rate already published.
            if not os.environ.get("REPO_TODAY") and \
                    pd.Timestamp.now(tz="UTC") >= desk.print_time_utc(r["target_date"]):
                st.caption(T["hero_print_passed"].format(
                    when=desk.run_time_et(str(desk.print_time_utc(r["target_date"])), LANG)))
            if int(r.get("range_unconfirmed", 0) or 0):
                st.warning(T["hero_unconfirmed"])
            # The live record is Track record's question: one line and a link.
            s = LIVE.dropna(subset=["realised_bp"]) if LIVE is not None else None
            if s is not None and len(s):
                # The SOFR range this card shows, scored against published SOFR.
                lh = s.apply(desk.level_hit, axis=1)
                line = T["hero_rec_line"].format(
                    k=int(lh.sum()), n=int(lh.notna().sum()),
                    start=desk.long_date(LIVE["target_date"].min(), LANG))
                text, _, link = line.rpartition(" · ")
                if "track" in NAV:   # a link that stays in the tab and keeps the language
                    st.markdown(text)
                    st.page_link(NAV["track"], label=link.split("]")[0].lstrip("["))
                else:
                    st.markdown(line)
        else:
            st.caption(T["desk_none"])
    turns = roll_cost.upcoming_turns(today(), turns_until(today()))
    if turns:
        with st.container(border=True, key="hero_turn"):
            d0, k0 = turns[0]
            left = roll_cost.days_until(STATE, d0)
            label = T["hero_turn_label"].format(kind=T[f"turn_{k0}"],
                                                date=desk.long_date(d0, LANG), days=left)
            if k0 == "year-end":
                prem = roll_cost.year_end_history(daily)["premium_bp"].dropna()
                last3 = prem.iloc[-3:]
                sep = "; " if LANG == "fr" else ", "
                st.metric(label, T["hero_ye_value"])
                st.caption(T["hero_ye_cap"].format(
                    n=len(prem), pmin=n(prem.min(), 0, sign=True), pmax=n(prem.max(), 0, sign=True),
                    last3=sep.join(n(v, 0, sign=True) for v in last3),
                    base=n(STATE.base_bp, 0, sign=True),
                    lo3=n(STATE.base_bp + last3.min(), 0, sign=True),
                    hi3=n(STATE.base_bp + last3.max(), 0, sign=True)))
            elif not roll_cost.tested(left):
                st.metric(label, T["outside_tested"])
                st.caption(T["outside_tested_cap"].format(max=roll_cost.MAX_TESTED_DAYS))
            else:
                q = roll_cost.turn_quantiles(COEFS, k0, STATE.scarcity, STATE.base_bp, left, POLICY)
                sc = TSCORE.loc[(k0, q["horizon"])]
                st.metric(label, f"{n(STATE.target_hi + q['q90'] / 100, 2)}\u00a0%")
                st.caption(T["hero_turn_cap"].format(cov=n(100 * sc["cover_q90"], 0),
                                                     kinds=T[f"turns_{k0}"],
                                                     q50=n(q["q50"], 1, sign=True)))


def run_status() -> None:
    """Run status for this job: did the rates
    and balances arrive, is a forecast out for a print still to come, and was
    the last call scored. Folded by default; the label carries the count."""
    rates = pd.Timestamp(daily["date"].max())
    if LIVE_ROW is not None:
        # Judge the last run on what was published when it ran. Each source
        # lags differently (the TGA by two settlement days), so a fixed
        # calendar-day limit flagged normal weekends as failures.
        run = LIVE_ROW["run_time_utc"]
        rates_ok = desk.run_got_inputs("rates", rates, run)
        bal_ok = (desk.run_got_inputs("rrp", TILE_DATE["rrp"], run)
                  and desk.run_got_inputs("tga", TILE_DATE["tga"], run))
    else:
        fresh = lambda d: (today() - pd.Timestamp(d)).days <= 4  # noqa: E731  a weekend plus a holiday
        rates_ok, bal_ok = fresh(rates), fresh(min(TILE_DATE["rrp"], TILE_DATE["tga"]))
    steps = [{"label": T["status_rates"], "ok": rates_ok,
              "detail": T["status_rates_d"].format(date=desk.long_date(rates, LANG))},
             {"label": T["status_bal"], "ok": bal_ok,
              "detail": T["status_bal_d"].format(rrp=desk.long_date(TILE_DATE["rrp"], LANG),
                                                 tga=desk.long_date(TILE_DATE["tga"], LANG))}]
    if LIVE_ROW is not None:
        steps.append({"label": T["status_issued"],
                      "ok": pd.Timestamp(LIVE_ROW["target_date"]) > rates,
                      "detail": T["status_issued_d"].format(
                          run=desk.run_time_et(LIVE_ROW["run_time_utc"], LANG),
                          target=desk.long_date(LIVE_ROW["target_date"], LANG))})
    else:
        steps.append({"label": T["status_issued"], "ok": False, "detail": T["status_issued_none"]})
    done = LIVE.dropna(subset=["realised_bp"]) if LIVE is not None else None
    if done is not None and len(done):
        last = done.iloc[-1]
        steps.append({"label": T["status_scored"], "ok": True,
                      "detail": T["status_scored_d"].format(
                          date=desk.long_date(last["target_date"], LANG),
                          p=n(last["realised_bp"], 1, sign=True), f=n(last["forecast_bp"], 1, sign=True))})
    else:
        steps.append({"label": T["status_scored"], "ok": False, "detail": T["status_scored_none"]})
    # Silent when every step is done; a warning names the steps that are not.
    # "Last call scored" pending is not a failure, and with no live log yet
    # the hero card already says so.
    failed = [st_["label"] for st_ in steps
              if not st_["ok"] and st_["label"] != T["status_scored"]]
    if failed and LIVE_ROW is not None:
        st.warning(T["status_warn"].format(steps=", ".join(failed)))


def turn_cards(past_only: bool = False) -> None:
    """Forecast shows the next turns with today's line. Track record shows
    the last turn that printed, scored against the last 90% line issued
    before 10:00 a.m. ET on the turn day."""
    cards = []
    past = daily[daily["month_end"] == 1].dropna(subset=["spread_hi_bp"])
    if past_only and len(past):
        last = past.iloc[-1]
        kind = ("year-end" if last["year_end"] == 1 else
                "quarter-end" if last["quarter_end"] == 1 else "month-end")
        q90 = None
        if ARCH_SCORED is not None:
            a = ARCH_SCORED[(ARCH_SCORED["date"] == last["date"]) & ARCH_SCORED["q90_bp"].notna()]
            # The last line a desk could have used: issued before 10:00 a.m. ET
            # on the turn day. A run after that (30 Nov 2026: 23:57 ET) is not
            # a forecast a trader could act on.
            cut = desk.desk_cutoff_utc(last["date"])
            a = a[pd.to_datetime(a["run_time_utc"], utc=True) < cut]
            if len(a):
                q90 = float(a.sort_values("run_time_utc").iloc[-1]["q90_bp"])
        cards.append({"date": last["date"], "kind": kind, "printed_bp": float(last["spread_hi_bp"]),
                      "q90_bp": q90})
    hist = roll_cost.year_end_history(daily)["printed_bp"]
    # The next turn already leads the hero column, so the cards start after it.
    upcoming = [] if past_only else roll_cost.upcoming_turns(today(), turns_until(today()))[1:4]
    for d, k in upcoming:
        left = roll_cost.days_until(STATE, d)
        c = {"date": pd.Timestamp(d), "kind": k, "days": left}
        if k == "year-end":
            c["hist_bp"] = float(hist.median())
        elif not roll_cost.tested(left):
            c["outside"] = True
        else:
            q = roll_cost.turn_quantiles(COEFS, k, STATE.scarcity, STATE.base_bp, left, POLICY)
            c.update(q90_bp=q["q90"], sofr_pct=STATE.target_hi + q["q90"] / 100)
        cards.append(c)
    # A turn beyond the tested horizon has no number to show, so it goes on
    # one muted line under the cards rather than in a card of its own.
    later = [c for c in cards if c.get("outside")]
    cards = [c for c in cards if not c.get("outside")]
    if cards:
        st.html(dashboard.turn_cards_html(cards, LANG))
    if later:
        st.html(dashboard.later_turns_html(later, roll_cost.MAX_TESTED_DAYS, LANG))


def with_naive(frame: pd.DataFrame) -> pd.DataFrame:
    """The naive forecast for each logged day: the deviation on its as-of
    date carried forward. Rows logged from 17 Dec 2026 store it at issuance
    (naive_bp); earlier rows get it from the daily table."""
    f = frame.copy()
    known = daily.set_index("date")["dev_bp"].clip(-25, 25)
    from_daily = pd.to_datetime(f["as_of_date"]).map(known)
    f["naive_bp"] = f["naive_bp"].fillna(from_daily) if "naive_bp" in f else from_daily
    return f


PERIODS = {"p7": 7, "p30": 30, "all": None}


def track_panel() -> None:
    """Today's call, then the live log scored every day with the same columns
    with error against naive, hit rate with its interval,
    and issue time against print time."""
    with st.container(border=True, key="track_panel"):
        st.subheader(T["track_title"], anchor="track")
        if LIVE_ROW is None:
            st.info(T["desk_none"])
            return
        row = LIVE_ROW
        if LIVE_SOURCE == "local":
            st.caption(T["desk_src_local"])
        target = desk.long_date(row["target_date"], LANG)
        if desk.is_stale(row["target_date"], os.environ.get("REPO_TODAY")):
            st.warning(T["desk_stale"].format(target=target))
        if int(row.get("range_unconfirmed", 0) or 0):
            st.warning(T["desk_unconfirmed"].format(target=target))

        start = desk.long_date(LIVE["target_date"].min(), LANG)
        all_scored = LIVE.dropna(subset=["realised_bp"])
        if not len(all_scored):
            st.caption(T["track_none_scored"].format(start=start))
            return
        per = st.segmented_control(T["trk_period"], list(PERIODS), default="all", required=True,
                                   format_func=lambda k: T[f"trk_{k}"], key="trk_period")
        s = with_naive(all_scored)
        if PERIODS.get(per):
            s = s[s["target_date"] > today() - pd.Timedelta(days=PERIODS[per])]
        if not len(s):
            st.caption(T["hz_none"])
            return
        # Two scorecards (peer review, 16 Dec 2026). Headline: the SOFR level
        # and range the Forecast page showed, against published SOFR. Second:
        # the model's own target, the capped deviation from the 60-day median.
        lv = desk.level_scorecard(s, daily)
        s = lv["frame"]
        e = (s["realised_bp"] - s["forecast_bp"]).abs()
        en = (s["realised_bp"] - s["naive_bp"]).abs()
        k, m = lv["hits"], lv["n"]
        lo, hi = desk.wilson(k, m)
        log = LIVE_ALL[LIVE_ALL["target_date"].isin(s["target_date"])]
        tm = desk.timing(log)
        a1, a2, a4 = st.container(key="trk_kpis").columns(3)
        a1.metric(T["trk_k_hit"], f"{k}/{m}")
        cap1 = T["trk_k_hit_cap"].format(lo=n(100 * lo, 0), hi=n(100 * hi, 0))
        cap1 += " · " + T["trk_dev_hits"].format(k=int(s["hit"].sum()), n=m)
        if lv["misses_unconfirmed"]:
            cap1 += " · " + T["trk_unconf_miss"].format(k=lv["misses_unconfirmed"])
        a1.caption(cap1)
        a2.metric(T["trk_k_mae"], n(lv["mae_bp"], 2))
        a2.caption(T["trk_k_mae_cap2"].format(nv=n(lv["mae_naive_bp"], 2), dm=n(e.mean(), 2),
                                              dn=n(en.mean(), 2)))
        # Headline: ready before the desk decides (review, 21 Dec 2026). Issued
        # before the print is always true for a same-day nowcast, so it moves
        # to the caption.
        a4.metric(T["trk_k_ready"], f"{tm['by_cutoff']}/{tm['n']}")
        cap4 = T["trk_k_ready_cap"].format(k=tm["before_print"], n=tm["n"], late=tm["after_day"])
        if tm["missing"]:
            cap4 += " · " + T["trk_missing"].format(
                days=", ".join(desk.long_date(x, LANG) for x in tm["missing"]))
        a4.caption(cap4)

        # The chart and the model table sit on the Forecast tab (race_panel,
        # best_table); this tab keeps the scores and the daily log.
        v = s.sort_values("target_date", ascending=False)
        view = pd.DataFrame({
            T["tr_target"]: date_col(v["target_date"]),
            T["tr_issued"]: [desk.run_time_et(r, LANG).split(" ", 1)[1] for r in v["run_time_utc"]],
            T["tr_fc"]: fmt_col(v["forecast_bp"], 1, sign=True),
            T["tr_range"]: fmt_col(v["lower_bp"], 1, sign=True) + " ; "
            + fmt_col(v["upper_bp"], 1, sign=True),
            T["tr_ar1"]: fmt_col(v["ar1_bp"], 1, sign=True),
            T["tr_real"]: fmt_col(v["realised_bp"], 1, sign=True),
            T["miss_err"]: fmt_col(v["realised_bp"] - v["forecast_bp"], 1, sign=True),
            T["tr_hit"]: [T["yes"] if h == 1 else T["no"] for h in v["hit"]],
            T["tr_sofr_range"]: fmt_col(v["implied_sofr_lo_pct"], 3) + "–"
            + fmt_col(v["implied_sofr_hi_pct"], 3),
            T["tr_sofr_real"]: fmt_col(v["realised_sofr_pct"], 2),
            T["tr_hit_level"]: [T["yes"] if h == 1 else T["no"] for h in v["level_hit"]],
        })
        with st.expander(T["trk_log"].format(n=len(v))):
            show_table("dl_live", view, v, signed=[T["tr_fc"], T["tr_real"], T["miss_err"]],
                       shade=[T["miss_err"]], height=280)
            st.caption(T["trk_cap"])


def level_chart(s: pd.DataFrame) -> None:
    """The SOFR the Forecast page showed for each day against the SOFR that
    printed, with the 80% range as a flat band and naive (the last published
    SOFR) dashed: the reference site's "forecast and market over the period"
    chart, on the headline scale."""
    d = s.dropna(subset=["realised_sofr_pct", "implied_sofr_pct"]).copy()
    if len(d) < 2:
        return
    d["date_s"] = date_col(d["target_date"])
    for c in ("implied_sofr_pct", "implied_sofr_lo_pct", "implied_sofr_hi_pct",
              "realised_sofr_pct", "naive_sofr"):
        d[c + "_s"] = fmt_col(d[c], 3)
    d["err_s"] = fmt_col(100 * (d["realised_sofr_pct"] - d["implied_sofr_pct"]), 1, sign=True)
    x = alt.X("target_date:T", title=None, axis=alt.Axis(format="%d %b", labelAngle=0,
                                                         tickCount="day", labelOverlap="greedy"))
    yscale = alt.Scale(zero=False, nice=True)
    tt = [alt.Tooltip("date_s:N", title=T["tt_date"]),
          alt.Tooltip("realised_sofr_pct_s:N", title=T["lc_print"]),
          alt.Tooltip("implied_sofr_pct_s:N", title=T["lc_model"]),
          alt.Tooltip("implied_sofr_lo_pct_s:N", title=T["lc_lo"]),
          alt.Tooltip("implied_sofr_hi_pct_s:N", title=T["lc_hi"]),
          alt.Tooltip("naive_sofr_s:N", title=T["lb_naive"]),
          alt.Tooltip("err_s:N", title=T["lc_err"])]
    band = (alt.Chart(d).mark_area(color=BAND, opacity=0.9)
            .encode(x=x, y=alt.Y("implied_sofr_lo_pct:Q", scale=yscale, title=T["lc_y"]),
                    y2="implied_sofr_hi_pct:Q"))
    naive = (alt.Chart(d.dropna(subset=["naive_sofr"]))
             .mark_line(color=MUTED, strokeWidth=1.2, strokeDash=[4, 3], interpolate="linear")
             .encode(x=x, y=alt.Y("naive_sofr:Q", scale=yscale)))
    model = (alt.Chart(d).mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(size=28))
             .encode(x=x, y=alt.Y("implied_sofr_pct:Q", scale=yscale), tooltip=tt))
    printed = (alt.Chart(d).mark_line(color=INK, strokeWidth=2, point=alt.OverlayMarkDef(size=28))
               .encode(x=x, y=alt.Y("realised_sofr_pct:Q", scale=yscale), tooltip=tt))
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["target_date"], empty=False,
                                clear="pointerout")
    rule = (alt.Chart(d).mark_rule(color=MUTED, strokeWidth=1)
            .encode(x=x, opacity=alt.condition(hover, alt.value(0.6), alt.value(0)), tooltip=tt)
            .add_params(hover))
    st.html(dashboard.legend_html([(T["lc_print"], INK, "line"), (T["lc_model"], BLUE, "line"),
                                   (T["lc_band"], BAND, "band"), (T["lb_naive"], MUTED, "dash")],
                                  T["lc_title"]))
    st.altair_chart(style((band + naive + rule + model + printed).properties(height=260)),
                    width="stretch")


def evolution_panel() -> None:
    """One turn's forecast, run after run, against what printed."""
    with st.container(border=True, key="evo_panel"):
        st.subheader(T["evo_title"], anchor="evolution")
        if ARCH_SCORED is None:
            st.caption(T["evo_none"])
            return
        a = archive.latest_per_day(ARCH_SCORED)
        a = a[a["kind"].fillna("").astype(str) != ""]
        if a.empty:
            st.caption(T["evo_none"])
            return
        turns = (a.groupby("date")
                  .agg(kind=("kind", "first"), printed=("realised_top_bp", "first"))
                  .reset_index().sort_values("date", ascending=False))
        printed = turns["printed"].notna().to_numpy()
        default = int(np.argmax(printed)) if printed.any() else 0
        labels = [f"{desk.long_date(d, LANG)} · {T[f'turn_{k}']}"
                  + ("" if pd.notna(p) else f" · {T['evo_pending']}")
                  for d, k, p in zip(turns["date"], turns["kind"], turns["printed"])]
        pick = st.selectbox(T["evo_pick"], range(len(turns)), index=default,
                            format_func=labels.__getitem__, key="evo_turn")
        day = turns.iloc[pick]["date"]
        g = a[a["date"] == day].sort_values("h", ascending=False).copy()
        g["path"] = g["base_bp"] + g["forecast_bp"]
        g["issued"] = date_col(pd.to_datetime(g["as_of_date"]))
        TABLES["dl_evolution"] = g[["run_time_utc", "as_of_date", "h", "date", "kind", "path",
                                    "q50_bp", "q90_bp", "q95_bp", "realised_top_bp"]].rename(
            columns={"path": "path_sofr_minus_top_bp"})
        series = {"path": T["evo_path"], "q50_bp": T["evo_q50"], "q90_bp": T["evo_q90"]}
        long = g.melt(id_vars=["h", "issued"], value_vars=list(series), var_name="s",
                      value_name="bp").dropna()
        long["s"] = long["s"].map(series)
        long["bp_s"] = fmt_col(long["bp"], 1, sign=True)
        dom = list(series.values())
        x = alt.X("h:Q", title=T["evo_x"], scale=alt.Scale(reverse=True),
                  axis=alt.Axis(tickMinStep=1, format="d"))
        lines = (alt.Chart(long).mark_line(point=True, strokeWidth=1.8)
                 .encode(x=x, y=alt.Y("bp:Q", title=T["fwd_y_top"]),
                         color=alt.Color("s:N", title=None, legend=alt.Legend(orient="top"),
                                         scale=alt.Scale(domain=dom, range=[BLUE, MUTED, RED])),
                         tooltip=[alt.Tooltip("issued:N", title=T["tt_date"]),
                                  alt.Tooltip("h:Q", title=T["tt_h"]),
                                  alt.Tooltip("s:N", title=T["tt_series"]),
                                  alt.Tooltip("bp_s:N", title=T["fwd_y_top"])]))
        layers = lines
        real = g["realised_top_bp"].dropna()
        if len(real):
            rd = pd.DataFrame({"y": [float(real.iloc[0])], "lab": [T["evo_print"] + " "
                               + n(float(real.iloc[0]), 1, sign=True)]})
            layers = layers + (alt.Chart(rd).mark_rule(strokeDash=[5, 4], color=INK, strokeWidth=1.5)
                               .encode(y="y:Q"))
            layers = layers + (alt.Chart(rd).mark_text(align="left", dy=-7, x=4, font=FONT,
                                                       fontSize=11, color=INK)
                               .encode(y="y:Q", text="lab:N"))
        st.altair_chart(style(layers.properties(height=260)), width="stretch")
        st.caption(T["evo_cap"])


def day_type_panel() -> None:
    """Backtest one-day errors by kind of target day (desk.error_by_day_type)."""
    with st.container(border=True, key="daytype_panel"):
        st.subheader(T["dt_title"], anchor="daytype")
        st.caption(T["dt_intro"])
        per = st.segmented_control(T["dt_period"], ["dt_2024", "dt_all"], default="dt_2024",
                                   required=True, format_func=T.get, key="dt_period")
        t = desk.error_by_day_type(oos, daily, "2024-01-01" if per == "dt_2024" else None)
        view = pd.DataFrame({T["dt_type"]: [T[f"dt_{k}"] for k in t["type"]],
                             T["dt_n"]: t["n"].astype(str),
                             T["dt_model"]: fmt_col(t["mae_model"], 2),
                             T["dt_ar1"]: fmt_col(t["mae_ar1"], 2),
                             T["dt_naive"]: fmt_col(t["mae_naive"], 2),
                             T["dt_bias"]: fmt_col(t["bias_model"], 2, sign=True)})
        show_table("dl_daytype", view, t, signed=[T["dt_bias"]])


def horizon_panel() -> None:
    """The archived paths scored by horizon, against the naive carry-forward."""
    with st.container(border=True, key="hz_panel"):
        st.subheader(T["hz_title"], anchor="horizon")
        hz = archive.by_horizon(ARCH_SCORED) if ARCH_SCORED is not None else pd.DataFrame()
        if hz.empty:
            st.caption(T["hz_none"])
            return
        view = pd.DataFrame({
            T["hz_h"]: [str(a) if a == b else f"{a}–{b}" for a, b in zip(hz["h_lo"], hz["h_hi"])],
            T["c_n"]: hz["n"].astype(str),
            T["hz_mae"]: fmt_col(hz["mae_bp"], 2),
            T["hz_naive"]: fmt_col(hz["mae_naive_bp"], 2),
            T["hz_gain"]: fmt_col(100 * hz["gain_vs_naive"], 0, sign=True) + "\u00a0%",
            T["hz_cov"]: fmt_col(100 * hz["cover80"], 0) + "\u00a0%",
            T["hz_sofr"]: fmt_col(hz["mae_sofr_bp"], 2),
            T["hz_sofr_naive"]: fmt_col(hz["mae_sofr_naive_bp"], 2),
            T["hz_q90"]: [("—" if m == 0 else f"{int(round(b * m))}/{m}")
                          for b, m in zip(hz["below_q90"].fillna(0), hz["n_turn_q90"])],
        })
        show_table("dl_horizon", view, hz, signed=[T["hz_gain"]])
        st.caption(T["hz_cap"])


def analog_table(kind: str) -> None:
    a = analogs.analogs(daily, {**STATE.scarcity, "base_bp": STATE.base_bp}, kind, today())
    view = pd.DataFrame({
        T["an_date"]: date_col(a["date"]),
        T["an_rrp"]: fmt_col(a["rrp_bn_lag1"], 1),
        T["an_tga"]: fmt_col(a["tga_bn_lag1"], 0),
        T["an_base"]: fmt_col(a["base_bp"], 1, sign=True),
        T["an_dist"]: fmt_col(a["distance"], 2),
        T["an_print"]: fmt_col(a["printed_bp"], 0, sign=True),
        T["an_p99"]: fmt_col(a["p99_bp"], 0, sign=True),
    })
    show_table("dl_analogs", view, a, signed=[T["an_base"], T["an_print"], T["an_p99"]])


RAW_MEDIANS: list[tuple[str, int, float]] = []   # (type, horizon, share at or below)


def turns_table(turns) -> pd.DataFrame:
    """One row per upcoming turn, numbers formatted for the active language;
    the raw numbers go to TABLES for the CSV download."""
    rows, raw = [], []
    dash = "—"
    for d, kind in turns:
        left = roll_cost.days_until(STATE, d)
        row = {T["tt_col_date"]: date_short(d, LANG), T["tt_col_type"]: T[f"turn_{kind}"],
               T["tt_col_days"]: str(left)}
        r = {"date": pd.Timestamp(d).date(), "type": kind, "days_left": left}
        if kind == "year-end":
            r.update(note="no model, history only")
            row.update({T["tt_col_p50"]: dash, T["tt_col_p90"]: dash, T["tt_col_p95"]: dash,
                        T["tt_col_sofr95"]: dash, T["tt_col_cov"]: T["turns_ye_cell"],
                        T["tt_col_n"]: str(int((daily["year_end"] == 1).sum()))})
        elif not roll_cost.tested(left):
            r.update(note=f"beyond the tested {roll_cost.MAX_TESTED_DAYS} settlement days")
            row.update({T["tt_col_p50"]: dash, T["tt_col_p90"]: dash, T["tt_col_p95"]: dash,
                        T["tt_col_sofr95"]: dash, T["tt_col_cov"]: T["outside_tested"],
                        T["tt_col_n"]: dash})
        else:
            q = roll_cost.turn_quantiles(COEFS, kind, STATE.scarcity, STATE.base_bp, left, POLICY)
            sc = TSCORE.loc[(kind, q["horizon"])]
            if not q["median_calibrated"]:
                RAW_MEDIANS.append((kind, q["horizon"], q["median_at_or_below"]))
            r.update(horizon=q["horizon"], q50_bp=q["q50"], q90_bp=q["q90"], q95_bp=q["q95"],
                     median="raw" if not q["median_calibrated"] else "calibrated",
                     median_at_or_below=q["median_at_or_below"],
                     sofr_at_q95_pct=STATE.target_hi + q["q95"] / 100,
                     cover_q50=sc["cover_q50"], cover_q90=sc["cover_q90"],
                     cover_q95=sc["cover_q95"], n=int(sc["n"]))
            row.update({
                T["tt_col_p50"]: n(q["q50"], 1, sign=True) + ("\u00a0†" if not q["median_calibrated"]
                                                               else ""),
                T["tt_col_p90"]: n(q["q90"], 1, sign=True),
                T["tt_col_p95"]: n(q["q95"], 1, sign=True),
                T["tt_col_sofr95"]: f"{n(STATE.target_hi + q['q95'] / 100, 2)}\u00a0%",
                T["tt_col_cov"]: "/".join(n(100 * sc[c], 0) for c in
                                          ("cover_q50", "cover_q90", "cover_q95")),
                T["tt_col_n"]: str(int(sc["n"])),
            })
        rows.append(row)
        raw.append(r)
    TABLES["dl_turns"] = pd.DataFrame(raw)
    return pd.DataFrame(rows)


TURNS_AHEAD_DAYS = 100


def turns_until(day) -> pd.Timestamp:
    """The Next turns window: 100 calendar days ahead, but never past the last
    date the settlement calendar covers."""
    return min(pd.Timestamp(day) + pd.Timedelta(days=TURNS_AHEAD_DAYS),
               market_calendar.COVERED_UNTIL)


def turns_panel() -> None:
    """Research's first section: the full quantile table behind the turn
    cards, how it is built, the desk notes, analogs and past year-ends."""
    with st.container(border=True, key="turns_panel"):
        st.subheader(T["turns_title"], anchor="turns")
        turns = roll_cost.upcoming_turns(today(), turns_until(today()))
        if not turns:
            st.info(T["turn_none"])
            return
        tab = turns_table(turns)
        widths = {"tt_col_date": 92, "tt_col_type": 84, "tt_col_days": 46, "tt_col_p50": 60,
                  "tt_col_p90": 60, "tt_col_p95": 60, "tt_col_sofr95": 88, "tt_col_cov": 100,
                  "tt_col_n": 36}
        show_table("dl_turns", tab, TABLES["dl_turns"],
                   signed=[T["tt_col_p50"], T["tt_col_p90"], T["tt_col_p95"]], row_height=30,
                   column_config={T[k]: st.column_config.TextColumn(width=w)
                                  for k, w in widths.items()})
        # Does the calibrated range beat the naive range at this turn's horizon?
        cmp_turn = next(((d, k) for d, k in turns if k in ("month-end", "quarter-end")
                         and roll_cost.tested(roll_cost.days_until(STATE, d))), None)
        if cmp_turn is not None:
            d1, k1 = cmp_turn
            h1 = roll_cost.turn_quantiles(COEFS, k1, STATE.scarcity, STATE.base_bp,
                                          roll_cost.days_until(STATE, d1), POLICY)["horizon"]
            nrg = pd.read_csv(PROC / "turn_naive_ranges.csv").set_index(["type", "horizon", "method"])
            mod, nai = nrg.loc[(k1, h1, "calibrated model")], nrg.loc[(k1, h1, "naive range")]
            if mod["pinball_q90"] < nai["pinball_q90"]:
                verdict = T["vs_beats"]
            elif abs(mod["at_or_below_q90"] - 0.9) < abs(nai["at_or_below_q90"] - 0.9):
                verdict = T["vs_loses"]
            else:
                verdict = T["vs_loses_both"]
            st.caption(T["turns_vs_naive"].format(
                h=h1, n=int(mod["n"]), kinds=T[f"turns_{k1}"], verdict=verdict,
                pm=n(mod["pinball_q90"], 2), pn=n(nai["pinball_q90"], 2),
                cm=n(100 * mod["at_or_below_q90"], 0), cn=n(100 * nai["at_or_below_q90"], 0)))
        if cmp_turn is not None:
            drv = roll_cost.line_drivers(COEFS, k1, STATE.scarcity, STATE.base_bp,
                                         roll_cost.days_until(STATE, d1), daily)
            if drv:
                sep = " ; " if LANG == "fr" else ", "
                st.caption(T["turns_drivers"].format(
                    date=desk.long_date(d1, LANG),
                    parts=sep.join(T[f"drv_{f}"].format(v=n(v, 1, sign=True)) for f, v in drv.items())))
        for kind, h, share in dict.fromkeys(RAW_MEDIANS):   # once per type and horizon
            st.caption(T["turns_raw_median"].format(kinds=T[f"turns_{kind}"], h=h,
                                                    above=n(100 * (1 - share), 0)))
        # Client note on the first upcoming turn: the numbers come from the
        # table above and the analog table, the words from a fixed template.
        d0, k0 = turns[0]
        left0 = roll_cost.days_until(STATE, d0)
        q0 = (None if k0 == "year-end" or not roll_cost.tested(left0) else
              roll_cost.turn_quantiles(COEFS, k0, STATE.scarcity, STATE.base_bp, left0, POLICY))
        an0 = analogs.analogs(daily, {**STATE.scarcity, "base_bp": STATE.base_bp}, k0, today())
        note = desk.client_note(k0, d0, left0, q0, an0["printed_bp"], LANG)
        forward_caption()
        with st.expander(T["desk_notes_title"]):
            if LIVE_ROW is not None:
                row = LIVE_ROW
                st.markdown(f"**{T['track_note_title']}**")
                flags = desk.flags_in_play(row, LANG)
                st.markdown(T["desk_flags"].format(flags=", ".join(flags) or T["desk_no_flags"]))
                line1, line2 = desk.morning_note(row, LANG)
                st.markdown(f"> {line1}  \n> {line2}")
            st.markdown(f"**{T['client_title']}**")
            st.code(note, language=None, wrap_lines=True)
        labels = [f"{desk.long_date(d, LANG)} · {T[f'turn_{k}']}" for d, k in turns]
        with st.expander(T["analogs_title"].format(kinds=T["turns_" + turns[0][1]])
                         if len(turns) == 1 else T["analog_pick"]):
            pick = st.selectbox(T["analog_pick"], range(len(turns)), format_func=labels.__getitem__,
                                key="analog_turn", label_visibility="collapsed")
            kind = turns[pick][1]
            if kind == "year-end":
                st.caption(T["turn_ye"].format(n=int((daily["year_end"] == 1).sum())))
            analog_table(kind)
        year_end_history_table()


def year_end_history_table() -> None:
    """Past year-end prints, labelled as history (Research, Turns section)."""
    hist = roll_cost.year_end_history(daily)
    p_ = hist["printed_bp"]
    st.markdown(f"**{T['ye_hist_title']}**")
    tab = pd.DataFrame({T["ye_year"]: hist["date"].dt.year.astype(str),
                        T["an_date"]: date_col(hist["date"]),
                        T["ye_print"]: fmt_col(p_, 0, sign=True),
                        T["ye_premium"]: fmt_col(hist["premium_bp"], 0, sign=True)})
    show_table("dl_ye", tab, hist, signed=[T["ye_print"], T["ye_premium"]])
    st.caption(T["calc_ye_stats"].format(min=n(p_.min(), 0, sign=True),
                                         max=n(p_.max(), 0, sign=True),
                                         med=n(p_.median(), 0, sign=True), n=len(p_)))


def year_end_block(res: dict) -> None:
    """In the calculator, a window with a year-end: the break-even print and
    a note that the figures price the rest. The history table is in Research."""
    if "ye_breakeven_bp" in res:
        st.caption(T["calc_ye_be2"].format(d=res["ye_days"],
                                           lvl=n(STATE.target_hi + res["ye_breakeven_bp"] / 100, 2)))
    if "central_pct" in res:
        st.caption(T["calc_ye_rest"])


CALC_NOTE_ARGS: dict = {}   # the full calculator note goes to Method


def calc_panel() -> None:
    """Inputs on the left, the answer on the right, so the panel uses the
    full width and reads as question then answer."""
    first = max(STATE.anchor_date, today())
    first = first if market_calendar.is_business_day(first) else market_calendar.next_business_day(first)
    with st.container(border=False, key="calc_panel"):
        st.caption(T["calc_benchmark"])
        fmt = "DD/MM/YYYY" if LANG == "fr" else "YYYY/MM/DD"
        left, right = st.columns([1, 1.15], gap="large")
        with left:
            c1, c2 = st.columns(2)
            s_ = c1.date_input(T["calc_start"], value=first.date(), format=fmt, key="calc_start")
            e_ = c2.date_input(T["calc_end"], value=(first + pd.Timedelta(days=28)).date(),
                               format=fmt, key="calc_end")
            q_ = st.number_input(T["calc_quote"],
                                 value=round(STATE.target_hi + STATE.base_bp / 100, 2),
                                 step=0.01, format="%.2f", key="calc_quote")
        res = roll_cost.price(s_, e_, q_, STATE, COEFS, forward=FWD)
        with right:
            if res["days"].empty:
                st.warning(T["calc_empty"])
                return
            if res["too_early"]:
                st.warning(T["calc_early"].format(date=desk.long_date(STATE.anchor_date, LANG)))
            if res["fomc"]:
                st.warning(T["calc_fomc"].format(
                    dates=", ".join(desk.long_date(x, LANG) for x in res["fomc"])))
            if res.get("untested"):
                st.warning(T["calc_untested"].format(
                    max=roll_cost.MAX_TESTED_DAYS,
                    dates=", ".join(desk.long_date(x, LANG) for x in res["untested"])))
            if res["year_end"] and not res["fomc"] and not res["too_early"] \
                    and not res.get("untested"):
                if "ye_days" in res:
                    st.markdown(T["calc_priced"].format(p=res["n_days"] - res["ye_days"],
                                                        n=res["n_days"], d=res["ye_days"]))
                year_end_block(res)
            if "central_pct" not in res:
                return
            m1, m2 = st.columns(2)
            m1.metric(T["calc_central"], f"{n(res['central_pct'], 3)}\u00a0%")
            m2.metric(T["calc_p90"], f"{n(res['p90_pct'], 3)}\u00a0%")
            m3, m4 = st.columns(2)
            m3.metric(T["calc_be"], f"{n(res['breakeven_bp'], 1, sign=True)}\u00a0{BP}")
            m4.metric(T["calc_be_p90"], f"{n(res['breakeven_p90_bp'], 1, sign=True)}\u00a0{BP}")
            v = roll_cost.verdict(res)
            if v:
                args = {"q": n(q_, 2), "be": n(abs(res["breakeven_bp"]), 1),
                        "be90": n(abs(res["breakeven_p90_bp"]), 1)}
                st.markdown(f"**{T['calc_' + v].format(**args)}**")
            r = res["rates"]
            CALC_NOTE_ARGS.update(n=res["n_days"], k=len(r), t=int(r["kind"].notna().sum()))
            st.caption(T["calc_note_short"].format(**CALC_NOTE_ARGS))


# Three pages, each rendering only its own content: st.navigation runs one
# page function per visit, so the
# Forecast page does not compute the backtest charts and vice versa.
# ------------------------------------------------------ simpler Forecast page
# Third pass after the reference site (21 Dec 2026): the D+1 page's shape.
# Purpose line, two answers, one chart where each model has its own colour
# against the print and runs on into the days ahead, and the table of which
# model did best. Track record is a tab of the same page.
AMBER, TEAL = C.get("amber", ORANGE), C.get("teal", BLUE)
MODELS = {"model": BLUE, "ar1": AMBER, "naive": MUTED}


def model_names() -> dict:
    return {"model": T["lb_model"], "ar1": "AR(1)", "naive": T["lb_naive"]}


def answer_cards() -> None:
    """Tomorrow's SOFR with each model's value as a chip, then the next
    turn. Long explanations move into the help tooltips."""
    names = model_names()
    with st.container(border=True, key="ans_print"):
        if LIVE_ROW is None:
            st.caption(T["desk_none"])
        else:
            r = LIVE_ROW
            ar1 = r["implied_sofr_pct"] + (r["ar1_bp"] - r["forecast_bp"]) / 100
            naive = r.get("naive_sofr_pct")
            target = desk.long_date(r["target_date"], LANG)
            # Once SOFR for the target is out (8:00 a.m. ET the next business
            # day), the forecast is history: the headline says so instead of
            # showing an expired number (independent review, 21 Dec 2026).
            stale = not os.environ.get("REPO_TODAY") and \
                pd.Timestamp.now(tz="UTC") >= desk.print_time_utc(r["target_date"])
            if stale:
                with st.container(key="ans_stale"):
                    st.metric(T["ans_stale_label"], T["ans_stale_value"])
                st.caption(T["ans_stale_cap"].format(
                    date=target,
                    when=desk.run_time_et(str(desk.print_time_utc(r["target_date"])), LANG),
                    due=desk.run_time_et(desk.next_run_utc(r["run_time_utc"]), LANG)))
                st.html(f'<p class="mlast">{html.escape(T["ans_last"].format(date=target))}</p>')
            else:
                st.metric(T["hero_print_label"].format(date=target),
                          f"{n(r['implied_sofr_pct'], 2)}\u00a0%",
                          help=T["hero_print_cap"].format(dev=n(r["forecast_bp"], 1, sign=True),
                                                          lo=n(r["implied_sofr_lo_pct"], 2),
                                                          hi=n(r["implied_sofr_hi_pct"], 2)))
            chips = [("model", r["implied_sofr_pct"]), ("ar1", ar1)]
            if naive is not None and naive == naive:
                chips.append(("naive", naive))
            st.html(dashboard.model_chips_html(
                [(names[k], MODELS[k], n(v, 3) + "\u00a0%") for k, v in chips],
                T["ans_range"].format(lo=n(r["implied_sofr_lo_pct"], 2),
                                      hi=n(r["implied_sofr_hi_pct"], 2))))
    turns = roll_cost.upcoming_turns(today(), turns_until(today()))
    if not turns:
        return
    with st.container(border=True, key="ans_turn"):
        d0, k0 = turns[0]
        left = roll_cost.days_until(STATE, d0)
        label = T["ans_turn_label2"].format(kind=T[f"turn_{k0}"], date=desk.long_date(d0, LANG))
        if k0 == "year-end":
            # One reference for the year-end everywhere on this page: SOFR in
            # percent, built as today's level (top of range plus 60-day median)
            # plus each past year-end's premium over its own median.
            prem = roll_cost.year_end_history(daily)["premium_bp"].dropna()
            last3 = prem.iloc[-3:]
            lvl = lambda bp: STATE.target_hi + (STATE.base_bp + bp) / 100  # noqa: E731
            sep = "; " if LANG == "fr" else ", "
            st.metric(label, f"{n(lvl(last3.min()), 2)}–{n(lvl(last3.max()), 2)}\u00a0%",
                      help=T["hero_ye_cap"].format(
                          n3=len(last3), last3=sep.join(n(v, 0, sign=True) for v in last3),
                          lo=n(lvl(last3.min()), 2), hi=n(lvl(last3.max()), 2), n=len(prem),
                          allo=n(lvl(prem.min()), 2), alhi=n(lvl(prem.max()), 2)))
            st.caption(T["ans_ye"])
        elif not roll_cost.tested(left):
            st.metric(label, T["outside_tested"],
                      help=T["outside_tested_cap"].format(max=roll_cost.MAX_TESTED_DAYS))
        else:
            q = roll_cost.turn_quantiles(COEFS, k0, STATE.scarcity, STATE.base_bp, left, POLICY)
            sc = TSCORE.loc[(k0, q["horizon"])]
            st.metric(label, f"{n(STATE.target_hi + q['q90'] / 100, 2)}\u00a0%",
                      help=T["hero_turn_cap"].format(cov=n(100 * sc["cover_q90"], 0),
                                                     kinds=T[f"turns_{k0}"],
                                                     q50=n(q["q50"], 1, sign=True)))
            st.caption(T["ans_turn_cap"].format(cov=n(100 * sc["cover_q90"], 0)))
        st.html(f'<p class="mlast">{html.escape(T["card_days"].format(d=left))}</p>')


def race_frame(last_n: int = 20) -> pd.DataFrame:
    """Long table for the race chart: one row per day and series, in SOFR %.
    Past days: each model's forecast and the print. Tomorrow: each model.
    Beyond: our model's path, as the forward file gives it."""
    rows = []
    if LIVE is not None:
        s = desk.level_scorecard(with_naive(LIVE.dropna(subset=["realised_bp"])), daily)["frame"]
        s = s.sort_values("target_date").tail(last_n)
        for _, r in s.iterrows():
            d = pd.Timestamp(r["target_date"])
            rows += [{"date": d, "series": "print", "v": r["realised_sofr_pct"], "part": "past"},
                     {"date": d, "series": "model", "v": r["implied_sofr_pct"], "part": "past",
                      "lo": r["implied_sofr_lo_pct"], "hi": r["implied_sofr_hi_pct"]},
                     {"date": d, "series": "ar1", "part": "past",
                      "v": r["implied_sofr_pct"] + (r["ar1_bp"] - r["forecast_bp"]) / 100},
                     {"date": d, "series": "naive", "v": r["naive_sofr"], "part": "past"}]
    if LIVE_ROW is not None:
        r = LIVE_ROW
        d = pd.Timestamp(r["target_date"])
        rows += [{"date": d, "series": "model", "v": r["implied_sofr_pct"], "part": "next",
                  "lo": r["implied_sofr_lo_pct"], "hi": r["implied_sofr_hi_pct"]},
                 {"date": d, "series": "ar1", "part": "next",
                  "v": r["implied_sofr_pct"] + (r["ar1_bp"] - r["forecast_bp"]) / 100}]
        if pd.notna(r.get("naive_sofr_pct")):
            rows.append({"date": d, "series": "naive", "v": r["naive_sofr_pct"], "part": "next"})
    if FWD is not None:
        f = FWD[FWD["h"] <= CONTEXT_DAYS * 2]
        f = f[f["kind"].fillna("") == ""]
        for _, r in f.iterrows():
            if pd.notna(r.get("implied_sofr_pct")) and (LIVE_ROW is None or
                                                        r["date"] > pd.Timestamp(LIVE_ROW["target_date"])):
                rows.append({"date": pd.Timestamp(r["date"]), "series": "model", "v": r["implied_sofr_pct"],
                             "part": "path"})
    out = pd.DataFrame(rows, columns=["date", "series", "v", "part", "lo", "hi"])
    return out.dropna(subset=["v"])


def next_turn_range() -> dict | None:
    """The next turn as a range in SOFR %, for the race chart: the median to
    the 90% line from the turn model, or for a year-end the last three
    year-ends' premiums on today's level. None beyond the tested horizon."""
    turns = roll_cost.upcoming_turns(today(), turns_until(today()))
    if not turns:
        return None
    d0, k0 = turns[0]
    left = roll_cost.days_until(STATE, d0)
    lvl = lambda bp: STATE.target_hi + (STATE.base_bp + bp) / 100  # noqa: E731
    if k0 == "year-end":
        last3 = roll_cost.year_end_history(daily)["premium_bp"].dropna().iloc[-3:]
        lo, hi = lvl(last3.min()), lvl(last3.max())
    elif roll_cost.tested(left):
        q = roll_cost.turn_quantiles(COEFS, k0, STATE.scarcity, STATE.base_bp, left, POLICY)
        lo, hi = STATE.target_hi + q["q50"] / 100, STATE.target_hi + q["q90"] / 100
    else:
        return None
    mark = {"month-end": "M", "quarter-end": "Q", "year-end": "Y"}[k0]
    return {"date": pd.Timestamp(d0), "lo": lo, "hi": hi, "mark": mark,
            "date_s": desk.long_date(d0, LANG),
            "label": f"{T['turn_' + k0]}: {n(lo, 2)}–{n(hi, 2)}\u00a0%"}


def race_panel() -> None:
    """One chart: the print in ink, each model in its own colour, a rule at
    today, and the next turn's 90% line to the right. Chips above switch a
    model on or off, as the reference site's model picker."""
    names = model_names()
    with st.container(border=True, key="race_panel"):
        st.subheader(T["race_title"], anchor="race")
        pick = st.pills(T["race_pick"], list(MODELS), default=list(MODELS), selection_mode="multi",
                        format_func=names.get, key="race_pick", label_visibility="collapsed")
        df = race_frame()
        if df.empty:
            st.info(T["desk_none"])
            return
        df["name"] = df["series"].map({**names, "print": T["lc_print"]})
        df["date_s"] = date_col(df["date"])
        df["v_s"] = fmt_col(df["v"], 3) + "\u00a0%"
        show = df[df["series"].isin(list(pick or []) + ["print"])]
        x = alt.X("date:T", title=None, axis=alt.Axis(format="%d %b", labelAngle=0,
                                                       labelOverlap="greedy", tickCount="day"))
        ysc = alt.Scale(zero=False, nice=True)
        y = alt.Y("v:Q", title=T["lc_y"], scale=ysc)
        dom = [names[k] for k in MODELS] + [T["lc_print"]]
        rng = [MODELS[k] for k in MODELS] + [INK]
        col = alt.Color("name:N", scale=alt.Scale(domain=dom, range=rng), legend=None)
        tt = [alt.Tooltip("date_s:N", title=T["tt_date"]), alt.Tooltip("name:N", title=T["race_series"]),
              alt.Tooltip("v_s:N", title=T["lc_y"])]
        layers = []
        band = show[(show["series"] == "model") & show["lo"].notna()] if "lo" in show else show.iloc[:0]
        if len(band):
            layers.append(alt.Chart(band).mark_area(color=BLUE, opacity=0.10)
                          .encode(x=x, y=alt.Y("lo:Q", scale=ysc, title=T["lc_y"]), y2="hi:Q"))
        past = show[show["part"].isin(["past", "next"])]
        for k in [k for k in MODELS if k in (pick or [])]:
            one = past[past["series"] == k]
            dash = [4, 3] if k == "naive" else [1, 0]
            layers.append(alt.Chart(one).mark_line(strokeWidth=2 if k == "model" else 1.6,
                                                   strokeDash=dash, color=MODELS[k],
                                                   point=alt.OverlayMarkDef(size=22, filled=True))
                          .encode(x=x, y=y, tooltip=tt))
        path = show[(show["series"] == "model") & show["part"].isin(["next", "path"])]
        if "model" in (pick or []) and len(path) > 1:
            layers.append(alt.Chart(path).mark_line(strokeWidth=2, strokeDash=[5, 3], color=BLUE,
                                                    point=alt.OverlayMarkDef(size=18, filled=False))
                          .encode(x=x, y=y, tooltip=tt))
        pr = show[show["series"] == "print"]
        layers.append(alt.Chart(pr).mark_line(strokeWidth=2.6, color=INK,
                                              point=alt.OverlayMarkDef(size=30, filled=True))
                      .encode(x=x, y=y, tooltip=tt))
        if len(pr):
            last = pd.DataFrame({"date": [pr["date"].max()], "lab": [T["race_today"]]})
            layers.append(alt.Chart(last).mark_rule(color=MUTED, strokeDash=[2, 2]).encode(x="date:T"))
            layers.append(alt.Chart(last).mark_text(align="left", dx=4, dy=-6, color=MUTED, fontSize=11,
                                                    font=FONT, baseline="top")
                          .encode(x="date:T", y=alt.value(0), text="lab:N"))
        nt = next_turn_range()
        if nt is not None:
            tdf = pd.DataFrame([nt])
            tt_t = [alt.Tooltip("date_s:N", title=T["tt_date"]), alt.Tooltip("label:N", title=T["race_turn"])]
            layers.append(alt.Chart(tdf).mark_rule(color=RED, strokeWidth=7, opacity=0.35)
                          .encode(x="date:T", y=alt.Y("lo:Q", scale=ysc), y2="hi:Q", tooltip=tt_t))
            layers.append(alt.Chart(tdf).mark_tick(color=RED, thickness=2, size=16)
                          .encode(x="date:T", y=alt.Y("hi:Q", scale=ysc), tooltip=tt_t))
            layers.append(alt.Chart(tdf).mark_text(color=RED, dy=-10, fontSize=11, font=FONT,
                                                   fontWeight="bold")
                          .encode(x="date:T", y=alt.Y("hi:Q", scale=ysc), text="mark:N"))
        legend = [(T["lc_print"], INK, "line")] + \
            [(names[k], MODELS[k], "dash" if k == "naive" else "line") for k in MODELS if k in (pick or [])]
        if "model" in (pick or []):
            legend.append((T["lc_band"], BLUE, "band"))
        if nt is not None:
            legend.append((T["race_turn"], RED, "dot"))
        st.html(dashboard.legend_html(legend, T["race_title"]))
        st.altair_chart(style(alt.layer(*layers).properties(height=320)), width="stretch")
        st.caption(T["race_cap2"])


def best_table() -> None:
    """Which model did best on published SOFR since going live: the
    reference site's model table, best row first and marked."""
    if LIVE is None:
        return
    s = desk.level_scorecard(with_naive(LIVE.dropna(subset=["realised_bp"])), daily)["frame"]
    bench = desk.level_benchmarks(s)
    if bench.empty:
        return
    names = model_names()
    with st.container(border=True, key="best_panel"):
        st.subheader(T["best_title"], anchor="best")
        win = bench.loc[bench["mae_bp"].idxmin(), "model"]
        st.html(dashboard.best_rows_html(
            [{"name": names[r["model"]], "colour": MODELS[r["model"]], "best": r["model"] == win,
              "mae": n(r["mae_bp"], 2), "bias": n(r["bias_bp"], 2, sign=True),
              "worst": n(r["worst_bp"], 1), "closest": n(100 * r["closest_share"], 0) + "\u00a0%",
              "gain": "–" if r["gain_vs_naive"] != r["gain_vs_naive"]
              else n(100 * r["gain_vs_naive"], 0, sign=True) + "\u00a0%"}
             for _, r in bench.iterrows()],
            [T["lb_name"], T["lb_mae"], T["lb_bias"], T["lb_worst"], T["lb_best"], T["lb_gain"]],
            T["best_chip"]))
        TABLES["dl_level_bench"] = bench
        st.caption(T["lb_cap"].format(n=int(bench["n"].iloc[0])))


def forecast_page() -> None:
    """Purpose line, then two tabs as on the reference site's D+1 page:
    Forecast (two answers beside the race chart, which model did best, the
    term-or-roll calculator folded) and Performance (the Track record page)."""
    run_status()
    st.html(f'<p class="purpose">{T["purpose"]}</p>')
    tab_f, tab_p = st.tabs([T["sub_forecast"], T["sub_perf"]])
    with tab_f:
        col_a, col_c = st.columns([1, 2.4])
        with col_a:
            answer_cards()
        with col_c:
            race_panel()
        best_table()
        with st.expander(T["calc_title"]):
            calc_panel()
        with st.expander(T["fwd_title"]):
            forward_panel()
            turn_cards()
    with tab_p:
        track_page()


def track_page() -> None:
    track_panel()
    turn_cards(past_only=True)
    evolution_panel()
    horizon_panel()


def benchmark_panel() -> None:
    """Research opens on the decision table the peer review asked for: for
    each turn type and horizon, the p90 line of the model, the naive range and
    the calendar-only historical premium (src/turn_quantiles.py)."""
    nr = pd.read_csv(PROC / "turn_naive_ranges.csv")
    nr = nr[nr["type"].isin(["month-end", "quarter-end"])]
    if "historical premium" not in set(nr["method"]):
        return
    cols = {"calibrated model": T["bm_model"], "naive range": T["bm_naive"],
            "historical premium": T["bm_prem"]}
    rows = []
    for (typ, h), g in nr.groupby(["type", "horizon"], sort=False):
        g = g.set_index("method")
        row = {T["bm_type"]: T[f"turn_{typ}"], T["bm_h"]: str(int(h))}
        for meth, label in cols.items():
            r = g.loc[meth]
            row[label] = T["bm_cell"].format(p=n(r["pinball_q90"], 2),
                                             k=int(round(r["at_or_below_q90"] * r["n"])), n=int(r["n"]))
        row[T["bm_best"]] = cols[g["pinball_q90"].idxmin()]
        rows.append(row)
    view = pd.DataFrame(rows)
    with st.container(border=True, key="bm_panel"):
        st.subheader(T["bm_title"], anchor="benchmark")
        st.caption(T["bm_lead"].format(
            nme=int(nr.loc[nr["type"] == "month-end", "n"].iloc[0]),
            nqe=int(nr.loc[nr["type"] == "quarter-end", "n"].iloc[0]),
            start=desk.long_date(nr["from"].min(), LANG)))
        show_table("dl_bench", view, nr)
        st.caption(T["bm_cap"])


def research_page() -> None:
    st.html(dashboard.navbar(LANG))
    benchmark_panel()
    turns_panel()
    st.divider()
    # ------------------------------------------------------- calendar: turn map
    rec = oos[oos["date"].dt.year >= 2024]
    dmt = pd.read_csv(PROC / "dm_test.csv").set_index("period")
    DM_ARGS = {"p24": n(dmt.loc["2024+", "p_two_sided"], 4),
               "pall": n(dmt.loc["all", "p_two_sided"], 2),
               "r2all": n(dmt.loc["all", "r2_vs_ar1"], 3, sign=True)}

    st.subheader(T["s2"], anchor="calendar")
    st.caption(T["cap_short_calendar"])

    # Diverging scale centred at 0 from the design's validated colours: blue
    # below the top of the range, the neutral band colour at 0, red above.
    LIM = 25
    DIV = alt.Scale(domain=[-LIM, 0, LIM], range=[BLUE, BAND, RED], clamp=True)
    TEXT_ON = "#FFFFFF" if MODE == "light" else C["bg"]   # text on saturated tiles
    TT_TILE = [alt.Tooltip("date_s:N", title=T["tt_date"]),
               alt.Tooltip("v_s:N", title=T["tt_value"]),
               alt.Tooltip("mark_s:N", title=T["tt_mark"])]


    def tile_text(data, x, y) -> alt.Chart:
        return (alt.Chart(data).mark_text(font=FONT, fontSize=10)
                .encode(x=x, y=y, text="lab:N", tooltip=TT_TILE,
                        color=alt.condition(f"abs(datum.v) > {LIM * 0.55}",
                                            alt.value(TEXT_ON), alt.value(INK))))


    TURN_MARK = {"year-end": "Y", "quarter-end": "Q", "month-end": "M"}
    hm = daily[daily["month_end"] == 1].copy()
    hm["year"] = hm["date"].dt.year.astype(str)
    hm["mon"] = hm["date"].dt.month.map(lambda m: T["months"][m - 1])
    hm["kind"] = np.where(hm["year_end"] == 1, "year-end",
                          np.where(hm["quarter_end"] == 1, "quarter-end", "month-end"))
    hm["mark"] = np.where(hm["kind"] == "month-end", "", hm["kind"].map(TURN_MARK))
    hm["mark_s"] = hm["kind"].map(lambda k: T[f"turn_{k}"])
    hm["v"] = hm["spread_hi_bp"]
    hm["v_s"] = fmt_col(hm["v"], 0, sign=True)
    hm["lab"] = hm["v_s"] + np.where(hm["mark"] != "", "\u00a0" + hm["mark"], "")
    hm["date_s"] = date_col(hm["date"])
    mx = alt.X("mon:O", sort=T["months"], title=None, axis=alt.Axis(labelAngle=0, orient="top"))
    my = alt.Y("year:O", title=None)
    turn_map = (alt.Chart(hm).mark_rect(cornerRadius=3, stroke=C["bg"], strokeWidth=1.5)
                .encode(x=mx, y=my, tooltip=TT_TILE,
                        color=alt.Color("v:Q", scale=DIV,
                                        legend=alt.Legend(title=BP, orient="bottom",
                                                          gradientLength=140, direction="horizontal"))))

    # The forward calendar at the top of the page replaces the old 40-day strip.
    st.altair_chart(style((turn_map + tile_text(hm, mx, my))
                          .properties(height=30 * hm["year"].nunique() + 120, title=T["ch_turnmap"])),
                    width="stretch")

    # Month-end premium by year and annual ON RRP usage, compact.
    dd = daily.dropna(subset=["dev_bp"]).copy()
    dd["dev_c"] = dd["dev_bp"].clip(-25, 25)
    prem = (dd.groupby("year")
            .apply(lambda g: g.loc[g.month_end == 1, "dev_c"].mean()
                   - g.loc[g.month_end == 0, "dev_c"].mean(), include_groups=False)
            .rename("premium_bp").reset_index())
    rrp = dd.groupby("year")["rrp_bn_t"].mean().rename("rrp_bn").reset_index()
    prem["premium_s"] = fmt_col(prem["premium_bp"], 2)
    prem["label_s"] = fmt_col(prem["premium_bp"], 1)
    rrp["rrp_s"] = fmt_col(rrp["rrp_bn"], 0)
    left, right = st.columns(2)
    bars = (alt.Chart(prem).mark_bar(color=BLUE, cornerRadiusTopLeft=3,
                                     cornerRadiusTopRight=3, size=20)
            .encode(x=alt.X("year:O", title=None),
                    y=alt.Y("premium_bp:Q", title=T["ax_bp"]),
                    tooltip=[alt.Tooltip("year:O", title=T["tt_year"]),
                             alt.Tooltip("premium_s:N", title=T["tt_premium"])]))
    labels = (alt.Chart(prem).mark_text(dy=-7, font=FONT, fontSize=10, color=INK)
              .encode(x="year:O", y="premium_bp:Q", text="label_s:N"))
    left.altair_chart(style((bars + labels).properties(height=220, title=T["ch_premium"])),
                      width="stretch")
    ubars = (alt.Chart(rrp).mark_bar(color=ORANGE, cornerRadiusTopLeft=3,
                                     cornerRadiusTopRight=3, size=20)
             .encode(x=alt.X("year:O", title=None),
                     y=alt.Y("rrp_bn:Q", title=T["ax_rrp"]),
                     tooltip=[alt.Tooltip("year:O", title=T["tt_year"]),
                              alt.Tooltip("rrp_s:N", title=T["tt_rrp"])]))
    right.altair_chart(style(ubars.properties(height=220, title=T["ch_rrp"])), width="stretch")

    st.divider()

    # ------------------------------------------------------------- the corridor
    st.subheader(T["s1"], anchor="corridor")
    st.caption(T["cap_short_corridor"])
    st.html(dashboard.strip_html(TILES, LANG))
    lo, hi = daily["date"].min().to_pydatetime(), daily["date"].max().to_pydatetime()
    # A fixed key keeps the chosen range when the language, and so the label,
    # changes.
    start, end = st.slider(T["date_range"], min_value=lo, max_value=hi, value=(lo, hi),
                           format=T["slider_format"], key="range")
    d = daily[(daily["date"] >= start) & (daily["date"] <= end)]

    # Four small multiples on one explicit date domain and one y-axis gutter, so
    # the panels line up by date in each row.
    X_DATE = alt.X("date:T", title=None,
                   scale=alt.Scale(domain=[pd.Timestamp(start).isoformat(),
                                           pd.Timestamp(end).isoformat()]))
    Y_GUTTER = 48
    GUTTER = alt.Axis(minExtent=Y_GUTTER, maxExtent=Y_GUTTER)

    band = (alt.Chart(d).mark_area(opacity=0.55, color=BAND)
            .encode(x=X_DATE,
                    y=alt.Y("target_lo:Q", title=T["ax_percent"], scale=alt.Scale(zero=False),
                            axis=GUTTER),
                    y2="target_hi:Q"))
    # Standing Repo Facility rate from data/srf_rates.csv, one row per FOMC
    # implementation note since the facility opened on 29 July 2021.
    d = pd.merge_asof(d.sort_values("date"),
                      SRF_RATES[["effective_date", "srf_rate_pct"]].rename(
                          columns={"effective_date": "date"}).sort_values("date"),
                      on="date", direction="backward")
    rates = d.melt(id_vars="date", value_vars=["sofr", "award_pct", "srf_rate_pct"],
                   var_name="series", value_name="pct").dropna()
    SERIES = [T["series_sofr"], T["series_award"], T["series_srf"]]
    rates["series"] = rates["series"].map(dict(zip(["sofr", "award_pct", "srf_rate_pct"], SERIES)))
    # Tooltip values are formatted here rather than by Vega, so they follow the
    # language.
    rates["date_s"] = date_col(rates["date"])
    rates["pct_s"] = fmt_col(rates["pct"], 2)
    lines = (alt.Chart(rates).mark_line(strokeWidth=1.6)
             .encode(x=X_DATE,
                     y=alt.Y("pct:Q", title=T["ax_percent"], scale=alt.Scale(zero=False)),
                     color=alt.Color("series:N", title=None,
                                     scale=alt.Scale(domain=SERIES, range=[BLUE, ORANGE, MUTED]),
                                     legend=alt.Legend(orient="top")),
                     strokeDash=alt.StrokeDash("series:N", legend=None,
                                               scale=alt.Scale(domain=SERIES,
                                                               range=[[1, 0], [1, 0], [5, 3]])),
                     tooltip=[alt.Tooltip("date_s:N", title=T["tt_date"]),
                              alt.Tooltip("series:N", title=T["tt_series"]),
                              alt.Tooltip("pct_s:N", title=T["tt_percent"])]))
    # 17 September 2019 reaches 325 bp against a normal range of about -10 to +30,
    # so the position axis is clipped and the spike is labelled rather than dropped.
    inside = d.dropna(subset=["carry_bp"]).copy()
    inside["date_s"] = date_col(inside["date"])
    inside["carry_s"] = fmt_col(inside["carry_bp"], 1)
    CLIP_HI = 70
    pos = (alt.Chart(inside).mark_line(strokeWidth=1.6, color=BLUE, clip=True)
           .encode(x=X_DATE,
                   y=alt.Y("carry_bp:Q", title=T["ax_position"].format(clip=CLIP_HI),
                           scale=alt.Scale(domain=[-15, CLIP_HI]), axis=GUTTER),
                   tooltip=[alt.Tooltip("date_s:N", title=T["tt_date"]),
                            alt.Tooltip("carry_s:N", title=T["tt_carry"])]))
    if len(inside):
        top = inside.loc[[inside["carry_bp"].idxmax()]].copy()
        top["lab"] = fmt_col(top["carry_bp"], 0) + "\u00a0" + BP
        top["y"] = CLIP_HI - 7
        pos = pos + (alt.Chart(top).mark_text(align="left", dx=6, font=FONT, fontSize=10, color=RED)
                     .encode(x="date:T", y=alt.Y("y:Q"), text="lab:N"))
    floor = (alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=MUTED, strokeWidth=1)
             .encode(y="y:Q"))

    usage = d.dropna(subset=["rrp_bn_t"]).copy()
    usage["date_s"] = date_col(usage["date"])
    usage["rrp_s"] = fmt_col(usage["rrp_bn_t"], 0)
    rrp_daily = (alt.Chart(usage).mark_area(color=ORANGE, opacity=0.75)
                 .encode(x=X_DATE, y=alt.Y("rrp_bn_t:Q", title=T["ax_srf"], axis=GUTTER),
                         tooltip=[alt.Tooltip("date_s:N", title=T["tt_date"]),
                                  alt.Tooltip("rrp_s:N", title=T["tt_rrp"])]))
    srf = SRF_TAKE[(SRF_TAKE["date"] >= start) & (SRF_TAKE["date"] <= end)].copy()
    srf["date_s"] = date_col(srf["date"])
    srf["srf_s"] = fmt_col(srf["srf_bn"], 1)
    take = (alt.Chart(srf).mark_bar(color=RED, width=2)
            .encode(x=X_DATE, y=alt.Y("srf_bn:Q", title=T["ax_srf"], axis=GUTTER),
                    tooltip=[alt.Tooltip("date_s:N", title=T["tt_date"]),
                             alt.Tooltip("srf_s:N", title=T["tt_srf"])]))

    g1, g2 = st.columns(2)
    g1.altair_chart(style((band + lines).properties(height=260, title=T["ch_band"])), width="stretch")
    g2.altair_chart(style((pos + floor).properties(height=260, title=T["ch_position"])),
                    width="stretch")
    g3, g4 = st.columns(2)
    g3.altair_chart(style(rrp_daily.properties(height=220, title=T["ch_rrp_daily"])), width="stretch")
    g4.altair_chart(style(take.properties(height=220, title=T["ch_srf"])), width="stretch")

    st.divider()

    # -------------------------------------------------------------- the model
    st.subheader(T["s3"], anchor="model")
    st.caption(T["cap_short_model"])
    k1, k2 = st.columns(2)
    k1.metric(T["tile_days"], n(len(daily)),
              help=T["tile_days_help"].format(last=date_short(daily["date"].max(), LANG)))
    k2.metric(T["tile_skill"], n(r2(rec["y"], rec["two_stage"], rec["ar1"]), 3, sign=True),
              help=T["tile_skill_help"].format(**DM_ARGS))


    def pval(p) -> str:
        return T["p_undefined"] if pd.isna(p) else n(p, 4)


    # Every comparison table has the naive benchmark (yesterday's value carried
    # forward, src/dm_test.py) as its first row.
    dm = pd.read_csv(PROC / "dm_test.csv")
    dmn = pd.read_csv(PROC / "dm_test_naive.csv")
    PERIOD = {"all": T["g_all"], "turn days": T["g_turn_days"], "other days": T["g_other"]}
    mn = dmn[(dmn["forecaster"] == "model") & (dmn["benchmark"] == "naive")].set_index("group")
    periods = ["all", "2024+"] + [p_ for p_ in dm["period"] if p_.isdigit()]
    rmse_raw = pd.DataFrame({
        "forecaster": ["naive", "AR(1)", "two-stage LASSO"],
        **{p_: [mn.at[p_, "rmse_benchmark_bp"], dm.set_index("period").at[p_, "rmse_ar1_bp"],
                dm.set_index("period").at[p_, "rmse_model_bp"]] for p_ in periods}})
    r2_view = pd.DataFrame({T["c_forecaster"]: [T["naive_label"], T["rule_ar1"], T["rule_lasso"]],
                            **{PERIOD.get(p_, p_): fmt_col(rmse_raw[p_], 2) for p_ in periods}})
    # Diebold-Mariano: the model against each benchmark, naive first.
    dm_long = pd.concat([
        mn.reset_index().rename(columns={"group": "period", "r2_vs_benchmark": "r2"})
          .assign(benchmark="naive"),
        dm.rename(columns={"r2_vs_ar1": "r2"}).assign(benchmark="AR(1)"),
    ], ignore_index=True)[["benchmark", "period", "n", "r2", "hln_stat", "p_two_sided"]]
    dm_view = pd.DataFrame({
        T["c_benchmark"]: dm_long["benchmark"].map({"naive": T["naive_label"], "AR(1)": T["rule_ar1"]}),
        T["c_period"]: dm_long["period"].map(lambda x: PERIOD.get(x, x)),
        T["c_n"]: dm_long["n"].astype(str),
        T["c_r2_bench"]: fmt_col(dm_long["r2"], 3, sign=True),
        T["c_hln"]: [T["p_undefined"] if pd.isna(v) else n(v, 2, sign=True) for v in dm_long["hln_stat"]],
        T["c_p"]: [pval(v) for v in dm_long["p_two_sided"]]})
    cov_raw = pd.read_csv(PROC / "interval_coverage.csv")
    GROUP = {"all": T["g_all"], "month-end": T["g_me"], "other days": T["g_other"],
             "quarter-end": T["g_qe"], "month-end, 2024+": T["g_me24"],
             "other days, 2024+": T["g_other24"]}
    cov_view = pd.DataFrame({T["c_group"]: cov_raw["group"].map(lambda g: GROUP.get(g, g)),
                             T["c_n"]: cov_raw["n"].astype(str),
                             T["c_cover"]: fmt_col(100 * cov_raw["coverage"], 1) + "\u00a0%",
                             T["c_below"]: fmt_col(100 * cov_raw["below"], 1) + "\u00a0%",
                             T["c_above"]: fmt_col(100 * cov_raw["above"], 1) + "\u00a0%",
                             T["c_width"]: fmt_col(cov_raw["mean_width_bp"], 2)})
    hz = pd.read_csv(PROC / "turn_quantile_horizons.csv")
    hz = hz[hz["type"].isin(["month-end", "quarter-end"]) & hz["version"].isin(["raw", "calibrated"])]
    # The naive range (src/turn_quantiles.py) leads each type and horizon.
    nr = pd.read_csv(PROC / "turn_naive_ranges.csv")
    nr = nr[(nr["method"] == "naive range") & nr["type"].isin(["month-end", "quarter-end"])]
    nr = nr.rename(columns={"at_or_below_q50": "cover_q50", "at_or_below_q90": "cover_q90",
                            "at_or_below_q95": "cover_q95"}).assign(version="naive")
    hz = pd.concat([nr[["type", "horizon", "version", "n", "cover_q50", "cover_q90", "cover_q95",
                        "pinball_q90"]], hz], ignore_index=True)
    hz["order"] = hz["version"].map({"naive": 0, "raw": 1, "calibrated": 2})
    hz = hz.sort_values(["type", "horizon", "order"]).drop(columns="order").reset_index(drop=True)
    hz_view = pd.DataFrame({
        T["c_type"]: hz["type"].map(lambda k: T[f"turn_{k}"]),
        T["c_h"]: hz["horizon"].astype(str),
        T["c_version"]: hz["version"].map({"naive": T["naive_label"], "raw": T["v_raw"],
                                           "calibrated": T["v_cal"]}),
        T["c_n"]: hz["n"].astype(str),
        T["c_cov3"]: ["/".join(n(100 * r[c], 0) for c in ("cover_q50", "cover_q90", "cover_q95"))
                      for _, r in hz.iterrows()],
        T["c_pin90"]: fmt_col(hz["pinball_q90"], 2)})

    tables = st.expander(T["show_tables"])
    t1, t2 = tables.columns(2)
    with t1:
        st.markdown(f"**{T['tb_rmse']}**")
        show_table("dl_r2", r2_view, rmse_raw)
    with t2:
        st.markdown(f"**{T['tb_dm']}**")
        # Only R² is coloured: a negative DM statistic means the model wins, so a
        # red/blue sign colour would read backwards there.
        show_table("dl_dm", dm_view, dm_long, signed=[T["c_r2_bench"]], height=320)
    t3, t4 = tables.columns(2)
    with t3:
        st.markdown(f"**{T['tb_cov']}**")
        show_table("dl_cov", cov_view, cov_raw)
    with t4:
        st.markdown(f"**{T['tb_turns']}**")
        show_table("dl_turnscores", hz_view, hz, height=260)

    # R² by year as bars, and the forecast with its 80% interval.
    o = oos.copy()
    o["year"] = o["date"].dt.year
    sk = (o.groupby("year")
          .apply(lambda g: r2(g["y"], g["two_stage"], g["ar1"]), include_groups=False)
          .rename("r2").reset_index())
    sk["sign"] = np.where(sk["r2"] >= 0, "adds", "hurts")   # internal, not shown
    sk["r2_s"] = fmt_col(sk["r2"], 3, sign=True)
    sk["label_s"] = fmt_col(sk["r2"], 2, sign=True)
    dv = (alt.Chart(sk).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3,
                                 cornerRadiusBottomLeft=3, cornerRadiusBottomRight=3, size=20)
          .encode(x=alt.X("year:O", title=None),
                  y=alt.Y("r2:Q", title=T["ax_r2"]),
                  color=alt.Color("sign:N", title=None,
                                  scale=alt.Scale(domain=["adds", "hurts"], range=[BLUE, RED]),
                                  legend=None),
                  tooltip=[alt.Tooltip("year:O", title=T["tt_year"]),
                           alt.Tooltip("r2_s:N", title=T["tt_r2"])]))
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=MUTED, strokeWidth=1).encode(y="y:Q")


    # dy is a mark property, not an encoding channel, so the label sits above a
    # positive bar and below a negative one via two layers rather than a condition.
    def dlabel(frame: pd.DataFrame, dy: int) -> alt.Chart:
        return (alt.Chart(frame).mark_text(dy=dy, font=FONT, fontSize=10, color=INK)
                .encode(x="year:O", y="r2:Q", text="label_s:N"))


    dlab = dlabel(sk[sk["r2"] >= 0], -7) + dlabel(sk[sk["r2"] < 0], 12)
    fan = o.dropna(subset=["lo80"]).tail(250).copy()
    fan["inside"] = np.where((fan["y"] >= fan["lo80"]) & (fan["y"] <= fan["hi80"]),
                             T["fan_inside"], T["fan_outside"])
    fan["date_s"] = date_col(fan["date"])
    fan["y_s"] = fmt_col(fan["y"], 1)
    fan["f_s"] = fmt_col(fan["two_stage"], 1)
    fan["band_s"] = fmt_col(fan["lo80"], 1) + " ; " + fmt_col(fan["hi80"], 1)
    fan_tt = [alt.Tooltip("date_s:N", title=T["tt_date"]),
              alt.Tooltip("y_s:N", title=T["tt_outcome"]),
              alt.Tooltip("f_s:N", title=T["tt_forecast"]),
              alt.Tooltip("band_s:N", title=T["tt_band"])]
    fx = alt.X("date:T", title=None)
    fband = (alt.Chart(fan).mark_area(opacity=0.7, color=BAND)
             .encode(x=fx, y=alt.Y("lo80:Q", title=T["ax_dev"]), y2="hi80:Q"))
    fline = (alt.Chart(fan).mark_line(strokeWidth=1.4, color=BLUE)
             .encode(x=fx, y="two_stage:Q", tooltip=fan_tt))
    fdots = (alt.Chart(fan).mark_point(filled=True, size=14)
             .encode(x=fx, y="y:Q",
                     color=alt.Color("inside:N", title=None,
                                     scale=alt.Scale(domain=[T["fan_inside"], T["fan_outside"]],
                                                     range=[MUTED, RED]),
                                     legend=alt.Legend(orient="top")),
                     tooltip=fan_tt))
    c1, c2 = st.columns(2)
    c1.altair_chart(style((dv + zero + dlab).properties(height=240, title=T["ch_r2"])),
                    width="stretch")
    c2.altair_chart(style((fband + fline + fdots).properties(height=240, title=T["ch_fan"])),
                    width="stretch")

    st.markdown(f"**{T['s3b']}**")
    imp = pd.read_csv(PROC / "permutation_importance.csv")
    KINDS = [T["kind_one"], T["kind_group"]]
    imp["kind"] = np.where(imp["n_cols"] > 1, KINDS[1], KINDS[0])
    # Group rows get a translated name; single predictors keep their variable name.
    imp["what"] = imp["what"].map(lambda w: T["groups"].get(w, w))
    for col, dec in (("mean_bp", 4), ("p10", 4), ("p90", 4)):
        imp[col + "_s"] = fmt_col(imp[col], dec, sign=True)
    TABLES["dl_importance"] = imp[["what", "n_cols", "mean_bp", "p10", "p90"]]
    order = imp.sort_values("mean_bp", ascending=False)["what"].tolist()
    # 19 categories: Altair drops labels to avoid overlap unless told not to.
    enc_y = alt.Y("what:N", sort=order, title=None,
                  axis=alt.Axis(labelOverlap=False, labelLimit=200))
    dots = (alt.Chart(imp).mark_point(filled=True, size=60)
            .encode(x=alt.X("mean_bp:Q", title=T["ax_rmse"]),
                    y=enc_y,
                    color=alt.Color("kind:N", title=None,
                                    scale=alt.Scale(domain=KINDS, range=[BLUE, ORANGE]),
                                    legend=alt.Legend(orient="top")),
                    tooltip=[alt.Tooltip("what:N", title=T["tt_predictor"]),
                             alt.Tooltip("mean_bp_s:N", title=T["tt_rmse"]),
                             alt.Tooltip("p10_s:N", title=T["tt_p10"]),
                             alt.Tooltip("p90_s:N", title=T["tt_p90"])]))
    whisk = (alt.Chart(imp).mark_rule(strokeWidth=2, opacity=0.65)
             .encode(x="p10:Q", x2="p90:Q", y=enc_y,
                     color=alt.Color("kind:N", legend=None,
                                     scale=alt.Scale(domain=KINDS, range=[BLUE, ORANGE]))))
    zline = (alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MUTED, strokeWidth=1)
             .encode(x="x:Q"))

    comp = pd.read_csv(PROC / "model_comparison.csv", parse_dates=["date"])
    # Naive first: yesterday's deviation carried forward, on the same dates.
    first = comp[comp["model"] == comp["model"].iloc[0]].merge(oos[["date", "naive"]], on="date")
    f24 = first[first["date"].dt.year >= 2024]
    rival = [{"model": "naive", "r2_vs_ar1": r2(first["y"], first["naive"], first["ar1"]),
              "r2_vs_ar1_2024": r2(f24["y"], f24["naive"], f24["ar1"]),
              "rmse_bp": float(np.sqrt(np.mean((first["y"] - first["naive"]) ** 2)))}]
    for name, g in comp.groupby("model", sort=False):
        g24 = g[g["date"].dt.year >= 2024]
        rival.append({"model": name, "r2_vs_ar1": r2(g["y"], g["pred"], g["ar1"]),
                      "r2_vs_ar1_2024": r2(g24["y"], g24["pred"], g24["ar1"]),
                      "rmse_bp": float(np.sqrt(np.mean((g["y"] - g["pred"]) ** 2)))})
    rival = pd.DataFrame(rival)
    rival_view = pd.DataFrame({T["c_model"]: rival["model"].map(
        lambda m: T["naive_label"] if m == "naive" else T["rivals"].get(m, m)),
                               T["c_r2_all"]: fmt_col(rival["r2_vs_ar1"], 3, sign=True),
                               T["c_r2_24"]: fmt_col(rival["r2_vs_ar1_2024"], 3, sign=True),
                               T["c_rmse"]: fmt_col(rival["rmse_bp"], 3)})
    i1, i2 = st.columns([1.3, 1])
    i1.altair_chart(style((whisk + dots + zline).properties(height=21 * len(imp) + 80)),
                    width="stretch")
    with i2:
        st.markdown(f"**{T['tb_rival']}**")
        show_table("dl_rival", rival_view, rival, signed=[T["c_r2_all"], T["c_r2_24"]])
    day_type_panel()

    st.divider()

    # ------------------------------------------------------ easy or hard day?
    st.subheader(T["s6"], anchor="confidence")
    st.caption(T["s6_cap"])
    CONF = pd.read_csv(PROC / "confidence_summary.csv")
    CTEST = pd.read_csv(PROC / "confidence_tests.csv")
    CGROUP = {"all": T["g_all"], "turn days": T["g_turn_days"], "other days": T["g_other"],
              "2024+": "2024+"}
    with st.expander(T["show_tables"]):
        show_table("dl_conf", pd.DataFrame({
            T["c_group"]: CONF["group"].map(CGROUP),
            T["c_level"]: CONF["level"].map(level_label),
            T["c_n"]: CONF["n"].astype(str),
            T["c_mae"]: fmt_col(CONF["mae_bp"], 2),
            T["c_cov80"]: fmt_col(100 * CONF["cover80"], 0) + "\u00a0%",
            T["c_spread"]: fmt_col(CONF["mean_spread_bp"], 2)}), CONF, height=300)
    rho = (CTEST[(CTEST["test"] == "spearman") & (CTEST["spread"] == "naive, AR(1), LASSO")]
           .set_index("group")["value"])
    icov = (CTEST[(CTEST["metric"] == "coverage") & (CTEST["group"] == "all")]
            .set_index("test")["value"])
    st.caption(T["s6_read"].format(r_all=n(rho["all"], 2), r_24=n(rho["2024+"], 2),
                                   ccov=n(100 * icov["interval conditional"], 0),
                                   cur=n(100 * icov["interval current"], 0)))

    st.divider()

    # ------------------------------------------------------------ is it worth it
    st.subheader(T["s4"], anchor="carry")
    RULE_NET = carry_rules(carry)
    RULE_NET_1BP = carry_rules(carry, 1.0)
    # The LASSO's edge over AR(1) is the gap between the two net figures as the
    # table shows them (5.273 - 5.270); unrounded it is 0.0025 bp.
    CARRY_ARGS = dict(prize=n(RULE_NET[4] - RULE_NET[0], 3),
                      edge=n(round(RULE_NET[3], 3) - round(RULE_NET[2], 3), 3),
                      lasso1=n(RULE_NET_1BP[3] - RULE_NET_1BP[0], 3, sign=True),
                      ar1_1=n(RULE_NET_1BP[2] - RULE_NET_1BP[0], 3, sign=True),
                      days=n(len(carry), 0))
    st.caption(T["cap_short_carry"].format(**CARRY_ARGS))
    always = carry["carry_bp"].mean()
    peak = daily_bt["carry_bp"].max()
    r1, r2c, r3 = st.columns([1, 1, 3])
    r1.metric(T["tile_carry"], f"{n(always, 2)}\u00a0{BP}", help=T["tile_carry_help"].format(**CARRY_ARGS))
    r2c.metric(T["tile_peak"], f"{n(peak)}\u00a0{BP}", help=T["tile_peak_help"])
    # Net carry of each placement rule at zero switching cost, computed from the
    # backtest's own decisions so the table cannot drift from carry_backtest.csv.
    # None marks the rule's own column, shown as a dash.
    NET = [round(v, 3) for v in RULE_NET]
    VS_ALWAYS = [None] + [round(v - RULE_NET[0], 3) for v in RULE_NET[1:]]
    VS_KNOWN = [round(v - RULE_NET[1], 3) if i != 1 else None for i, v in enumerate(RULE_NET)]
    RULES = ["always lend", "known only, no model", "AR(1)", "two-stage LASSO", "perfect foresight"]
    dash = lambda v: "—" if v is None else n(v, 3, sign=True)  # noqa: E731
    rules = pd.DataFrame({
        T["col_rule"]: [T[k] for k in ("rule_always", "rule_known", "rule_ar1",
                                       "rule_lasso", "rule_perfect")],
        T["col_net"]: [n(v, 3) for v in NET],
        T["col_vs_always"]: [dash(v) for v in VS_ALWAYS],
        T["col_vs_known"]: [dash(v) for v in VS_KNOWN],
    })
    with r3:
        show_table("dl_rules", rules, pd.DataFrame({"rule": RULES, "net_bp": NET,
                                                    "vs_always_lend_bp": VS_ALWAYS,
                                                    "vs_known_only_bp": VS_KNOWN}),
                   signed=[T["col_vs_always"], T["col_vs_known"]])

    st.divider()

    # ------------------------------------------------------- what the range is worth
    st.subheader(T["s5"], anchor="value")
    st.caption(T["s5_cap"])
    TV = load_turn_value()


    def value_table(kind: str) -> pd.DataFrame:
        """Calibrated model against the naive range for one turn type, by horizon."""
        g = TV[TV["type"] == kind].sort_values(["horizon", "method"])
        return pd.DataFrame({
            T["tv_h"]: g["horizon"].astype(str).to_numpy(),
            T["tv_method"]: [T["tv_model"] if m == "calibrated model" else T["tv_naive"]
                             for m in g["method"]],
            T["tv_hits"]: [f"{h}/{k}" for h, k in zip(g["hits"], g["n"])],
            T["tv_cush"]: [n(v, 1) for v in g["mean_cushion_bp"]],
            T["tv_over"]: [n(v, 2) for v in g["mean_overshoot_bp"]],
            T["tv_worst"]: [n(v, 1) for v in g["worst_overshoot_bp"]],
            T["tv_cush_usd"]: [n(v, 0) for v in g["mean_cushion_usd_per_bn"]],
            T["tv_over_usd"]: [n(v, 0) for v in g["mean_overshoot_usd_per_bn"]],
        })


    qe_tv = TV[TV["type"] == "quarter-end"]
    by_m = {m: g for m, g in qe_tv.groupby("method")}
    mod, nv = by_m["calibrated model"], by_m["naive range"]
    vt = st.expander(T["show_tables"])
    v1, v2 = vt.columns(2)
    with v1:
        st.markdown(f"**{T['tv_qe']}**")
        show_table("dl_value_qe", value_table("quarter-end"), qe_tv)
    with v2:
        st.markdown(f"**{T['tv_me']}**")
        show_table("dl_value_me", value_table("month-end"), TV[TV["type"] == "month-end"])
    st.caption(T["s5_read"].format(
        n=int(mod["n"].sum()), m_miss=int((mod["n"] - mod["hits"]).sum()),
        v_miss=int((nv["n"] - nv["hits"]).sum()),
        m_worst=n(mod["worst_overshoot_bp"].max(), 1), v_worst=n(nv["worst_overshoot_bp"].max(), 1),
        m_cush=n((mod["mean_cushion_bp"] * mod["n"]).sum() / mod["n"].sum(), 1),
        v_cush=n((nv["mean_cushion_bp"] * nv["n"]).sum() / nv["n"].sum(), 1)))
    st.caption(T["s5_caveat"])
    HARD = pd.read_csv(PROC / "turn_quantiles_horizon.csv")
    HARD = HARD[(HARD["horizon"] == 1) & HARD["q90_cal"].notna()].assign(
        over=lambda f: f["y"] - f["q90_cal"]).sort_values("over", ascending=False)
    vt.markdown(f"**{T['hard_title']}**")
    top = HARD.head(5)
    with vt:
        show_table("dl_hard", pd.DataFrame({
            T["an_date"]: date_col(pd.to_datetime(top["date"])),
            T["c_type"]: top["type"].map(lambda k: T[f"turn_{k}"]),
            T["an_print"]: fmt_col(top["y"], 0, sign=True),
            T["hard_line"]: fmt_col(top["q90_cal"], 1, sign=True),
            T["hard_over"]: fmt_col(top["over"], 1, sign=True)}), HARD,
                   signed=[T["hard_over"]])
    st.caption(T["hard_cap"].format(n=len(HARD), k=int((HARD["over"] > 0).sum())))

    st.divider()

    # ----------------------------------------------------------------- method
    st.subheader(T["method_title"], anchor="method")
    with st.expander(T["about_title"]):
        st.markdown(T["intro"])
    with st.expander(T["m_turns"]):
        st.markdown(T["turns_intro"].format(rrp=n(STATE.scarcity["rrp_bn_lag1"], 1),
                                            tga=n(STATE.scarcity["tga_bn_lag1"], 0),
                                            base=n(STATE.base_bp, 1, sign=True)))
        st.markdown(T["turns_table_note"])
        st.markdown(T["analogs_note"])
        st.markdown(T["calc_note"].format(**CALC_NOTE_ARGS) if CALC_NOTE_ARGS
                    else T["calc_note"].split(". ", 1)[-1])
    with st.expander(T["m_corridor"]):
        st.markdown(T["cap1"])
        st.markdown(T["cap_srf"].format(n=len(SRF_RATES)))
    with st.expander(T["m_calendar"]):
        st.markdown(T["cap2"])
    with st.expander(T["m_model"]):
        cov = cov_raw.set_index("group")["coverage"]
        st.markdown(T["cap3"])
        st.markdown(T["cap3_dm"].format(**DM_ARGS))
        st.markdown(T["cap_fan"].format(all=n(100 * cov["all"], 1), me=n(100 * cov["month-end"], 1),
                                        qe=n(100 * cov["quarter-end"], 1),
                                        other=n(100 * cov["other days"], 1)))
    with st.expander(T["m_importance"]):
        st.markdown(T["cap3b"])
    with st.expander(T["m_conf"]):
        st.markdown(T["s6_intro"])
    with st.expander(T["m_carry"]):
        st.markdown(T["s4_intro"])
        st.markdown(T["conclusion"].format(**CARRY_ARGS))
    with st.expander(T["m_value"]):
        st.markdown(T["s5_intro"])
    with st.expander(T["m_timing"]):
        st.markdown(T["timing_table"])
        st.markdown(T["timing_note"])
        st.markdown(T["sources"])

PAGES = {"forecast": (forecast_page, "tab_forecast", ":material/show_chart:"),
         "research": (research_page, "tab_research", ":material/science:")}
# REPO_PAGE picks the page a session opens on (default: forecast). The value
# "all" renders every page in one run, for the tests that check the whole app
# at once; AppTest cannot switch between function pages.
ONLY = os.environ.get("REPO_PAGE", "forecast")
NAV: dict = {}
if ONLY == "all":
    for fn, _, _ in PAGES.values():
        fn()
else:
    NAV.update({k: st.Page(fn, title=T[key], icon=icon, url_path=k, default=(k == ONLY))
                for k, (fn, key, icon) in PAGES.items()})
    st.navigation(list(NAV.values()), position="top").run()

# ----------------------------------------------------------------- footer
st.divider()
st.markdown(T["footer_sources"])
st.html(f'<p class="disclaimer">{T["disclaimer"]}</p>')
