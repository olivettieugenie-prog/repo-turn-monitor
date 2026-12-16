"""Header, section links and market strip for the dashboard layout.

Pure functions returning data or HTML strings, so tests can check them
without a browser. Colours are CSS variables set by app.py; every change is
also signed, so colour never carries the meaning on its own.
"""
from __future__ import annotations

import html
from pathlib import Path

import pandas as pd

from i18n import STRINGS, num

ROOT = Path(__file__).resolve().parent.parent
# The page has three tabs. Anchors only scroll within the visible tab, so the
# sticky section links cover the long Research tab alone.
TABS = {
    "forecast": ["forward", "term-roll"],
    "track": ["track", "evolution", "horizon"],
    "research": ["benchmark", "turns", "calendar", "corridor", "model", "daytype", "confidence", "carry",
                 "value", "method"],
}
# Day-type errors sit inside the Model section, so they get no link of their own.
SECTIONS = [s for s in TABS["research"] if s != "daytype"]
ALL_SECTIONS = [s for tab in TABS.values() for s in tab]


def css_vars(c: dict) -> str:
    """CSS variables for style.css from the active design's palette.
    Up is the palette's blue and down its red: both read at 4.5:1 or more as
    text on the page and tile backgrounds in light and dark."""
    return (f":root{{--ink:{c['ink']};--muted:{c['muted']};--grid:{c['grid']};"
            f"--surface:{c['surface']};--bg:{c['bg']};--up:{c['blue']};--down:{c['red']};}}")


def stylesheet(c: dict) -> str:
    css = (ROOT / "src" / "style.css").read_text()
    return f"<style>{css_vars(c)}\n{css}</style>"


def navbar(lang: str) -> str:
    t = STRINGS[lang]
    links = "".join(f'<a href="#{s}">{html.escape(t["nav_" + s.replace("-", "_")])}</a>'
                    for s in SECTIONS)
    return f'<nav class="navbar" aria-label="{html.escape(t["nav_label"])}">{links}</nav>'


# ---------------------------------------------------------------- strip
def _short(ts, lang: str) -> str:
    ts = pd.Timestamp(ts)
    return f"{ts.day} {STRINGS[lang]['months'][ts.month - 1]}"


def strip_tiles(daily: pd.DataFrame, live_row: pd.Series | None, srf_rates: pd.DataFrame,
                srf_takeup: pd.DataFrame) -> list[dict]:
    """Eight tiles: value, change since the previous observation, and the
    date of the observation. Rates in percent with changes in bp; balances
    in USD bn with changes in bn."""
    d = daily.sort_values("date")
    last, prev = d.iloc[-1], d.iloc[-2]
    tiles = []

    def rate(key, col):
        tiles.append({"key": key, "kind": "rate", "value": float(last[col]),
                      "change": (float(last[col]) - float(prev[col])) * 100, "date": last["date"]})

    rate("sofr", "sofr")
    rate("effr", "effr")
    tiles.append({"key": "range", "kind": "range", "value": (float(last["target_lo"]),
                                                             float(last["target_hi"])),
                  "change": (float(last["target_hi"]) - float(prev["target_hi"])) * 100,
                  "date": last["date"]})
    rate("award", "award_pct")

    r = srf_rates.sort_values("effective_date").set_index("effective_date")["srf_rate_pct"]
    now, before = r.asof(last["date"]), r.asof(prev["date"])
    tiles.append({"key": "srf_rate", "kind": "rate", "value": float(now),
                  "change": (float(now) - float(before)) * 100, "date": last["date"]})

    if live_row is not None:
        tiles.append({"key": "rrp", "kind": "bn", "value": float(live_row["rrp_bn"]),
                      "change": float(live_row["d_rrp_bn"]), "date": pd.Timestamp(live_row["rrp_date"]),
                      "dec": 1})
        tiles.append({"key": "tga", "kind": "bn", "value": float(live_row["tga_bn"]),
                      "change": float(live_row["d_tga_bn"]), "date": pd.Timestamp(live_row["tga_date"]),
                      "dec": 0})
    else:
        tiles.append({"key": "rrp", "kind": "bn", "value": float(last["rrp_bn_t"]),
                      "change": float(last["rrp_bn_t"] - prev["rrp_bn_t"]), "date": last["date"],
                      "dec": 1})
        tiles.append({"key": "tga", "kind": "bn", "value": float(last["tga_bn_lag1"]),
                      "change": float(last["d_tga_bn_lag1"]),
                      "date": pd.Timestamp(last["tga_lag1_date"]), "dec": 0})

    s = srf_takeup.sort_values("date")
    tiles.append({"key": "srf_take", "kind": "bn", "value": float(s["srf_bn"].iloc[-1]),
                  "change": float(s["srf_bn"].iloc[-1] - s["srf_bn"].iloc[-2]),
                  "date": s["date"].iloc[-1], "dec": 1})
    return tiles


def direction(change: float, eps: float = 1e-9) -> str:
    return "up" if change > eps else ("down" if change < -eps else "flat")


def format_tile(t: dict, lang: str) -> dict:
    """Localised strings for one tile: label, value, signed change, date."""
    s = STRINGS[lang]
    if t["kind"] == "range":
        lo, hi = t["value"]
        value = f"{num(lo, 2, lang)}–{num(hi, 2, lang)} %"
    elif t["kind"] == "rate":
        value = f"{num(t['value'], 2, lang)} %"
    else:
        value = s["desk_level"].format(v=num(t["value"], t["dec"], lang))
    if t["kind"] == "bn":
        chg = num(t["change"], t["dec"], lang, sign=True)
        chg = f"{chg} {s['strip_bn']}"
    else:
        chg = f"{num(t['change'], 0, lang, sign=True)} {s['bp']}"
    # Direction follows the change as displayed, so a change that rounds to
    # zero reads "±0" and is not coloured.
    dirn = direction(round(t["change"], 0 if t["kind"] != "bn" else t["dec"]))
    if dirn == "flat":
        chg = f"±0 {s['bp'] if t['kind'] != 'bn' else s['strip_bn']}"
    return {"label": s[f"strip_{t['key']}"], "value": value, "change": chg,
            "dir": dirn, "date": _short(t["date"], lang)}


def strip_html(tiles: list[dict], lang: str) -> str:
    s = STRINGS[lang]
    cells = []
    for t in tiles:
        f = format_tile(t, lang)
        title = s["strip_tip"].format(label=f["label"], date=f["date"])
        cells.append(
            f'<div class="strip-tile" title="{html.escape(title)}">'
            f'<div class="t-label">{html.escape(f["label"])}</div>'
            f'<div class="t-value">{html.escape(f["value"])}</div>'
            f'<div class="t-foot"><span class="t-chg {f["dir"]}">{html.escape(f["change"])}</span>'
            f'<span class="t-date">{html.escape(f["date"])}</span></div></div>')
    return f'<div class="strip" role="list">{"".join(cells)}</div>'


# ---------------------------------------------------------- turn cards
def turn_cards_html(cards: list[dict], lang: str) -> str:
    """One card per turn: the last turn that printed, then the next ones.

    Each card dict has date, kind, and either printed_bp (with q90_bp, which
    may be None) or, for an upcoming turn, days and q90_bp with sofr_pct, or
    hist_bp for a year-end. The colour of a printed card follows whether the
    print stayed at or below the 90% line, and the words say it too."""
    s = STRINGS[lang]
    out = []
    for c in cards:
        head = f'{c["date"].day} {s["months"][c["date"].month - 1]} {c["date"].year}'
        kind = s[f'turn_{c["kind"]}']
        if c.get("printed_bp") is not None:
            v = num(c["printed_bp"], 1, lang, sign=True)
            q = c.get("q90_bp")
            if q is None or q != q:
                foot, cls = s["card_noline"], "flat"
            elif c["printed_bp"] <= q:
                foot, cls = s["card_held"].format(q=num(q, 1, lang, sign=True)), "up"
            else:
                foot, cls = s["card_broke"].format(q=num(q, 1, lang, sign=True)), "down"
            value = s["card_printed"].format(v=v)
            when = ""
        else:
            cls = "flat"
            when = s["card_days"].format(d=c["days"])
            if c.get("outside"):
                value = s["outside_tested"]
            elif c.get("q90_bp") is not None:
                value = s["card_line"].format(v=num(c["q90_bp"], 1, lang, sign=True),
                                              s=num(c["sofr_pct"], 2, lang))
            else:
                value = s["card_hist"].format(v=num(c["hist_bp"], 0, lang, sign=True))
            foot = s["card_awaiting"]
        badge = (f'<span class="badge">{html.escape(s["day_badge"].format(d=c["days"]))}</span>'
                 if c.get("days") is not None else "")
        out.append(
            f'<div class="turn-card{" past" if c.get("printed_bp") is not None else ""}" role="listitem">'
            f'<div class="t-label">{badge}{html.escape(kind + (" · " + when if when else ""))}</div>'
            f'<div class="t-head">{html.escape(head)}</div>'
            f'<div class="t-line">{html.escape(value)}</div>'
            f'<div class="t-foot {cls}">{html.escape(foot)}</div></div>')
    return (f'<div class="turn-cards" role="list" aria-label="{html.escape(s["cards_aria"])}">'
            f'{"".join(out)}</div>')


# ------------------------------------------------- second UI pass (Dec 2026)
# Small HTML pieces taken from the reference site's layout: an eyebrow over
# the title, a lead line per page, chips, legend chips above a chart, a
# nested error box and a run status list. All colours are CSS variables.
def eyebrow_html(text: str) -> str:
    return f'<p class="eyebrow">{html.escape(text)}</p>'


def lead_html(text: str) -> str:
    return f'<p class="lead">{html.escape(text)}</p>'


def chips_html(labels: list[str]) -> str:
    cells = "".join(f'<span class="chip">{html.escape(x)}</span>' for x in labels)
    return f'<div class="chips">{cells}</div>'


def legend_html(items: list[tuple[str, str, str]], aria: str = "") -> str:
    """Legend chips above a chart. Each item is (label, colour, mark) with mark
    one of line, dash, dot, diamond, band. The mark shape repeats the chart's,
    so a series is not told apart by colour alone."""
    out = []
    for label, colour, mark in items:
        out.append(f'<span class="lg"><span class="lg-mark lg-{mark}" style="--c:{colour}"></span>'
                   f'{html.escape(label)}</span>')
    return f'<div class="legend" role="list" aria-label="{html.escape(aria)}">{"".join(out)}</div>'


def gain_html(title: str, value: str, unit: str, line: str, foot: str, better: bool) -> str:
    """The nested error box of the answer column: our mean error, big, and the
    naive benchmark with the gain under it. The sign is in the words."""
    cls = "up" if better else "down"
    return (f'<div class="gain-box"><div class="g-title">{html.escape(title)}</div>'
            f'<div class="g-value">{html.escape(value)}<span class="g-unit">{html.escape(unit)}</span></div>'
            f'<div class="g-line {cls}">{html.escape(line)}</div>'
            f'<div class="g-foot">{html.escape(foot)}</div></div>')


def status_html(steps: list[dict]) -> str:
    """Run status: one row per step with a dot, a label and a detail line.
    A done step has a filled dot, a pending one a hollow dot."""
    rows = "".join(
        f'<li class="{"ok" if s["ok"] else "wait"}"><span class="dot" aria-hidden="true"></span>'
        f'<span class="s-label">{html.escape(s["label"])}</span>'
        f'<span class="s-detail">{html.escape(s["detail"])}</span></li>' for s in steps)
    return f'<ul class="status">{rows}</ul>'
