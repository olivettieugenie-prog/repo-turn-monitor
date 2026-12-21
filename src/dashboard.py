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
# Two pages since the third pass after the reference site (21 Dec 2026):
# Forecast, with Forecast and Performance tabs (the old Track record page),
# and How it works, whose full research is folded in one expander. With a
# live log the Forecast page also shows "best" (which model did best).
TABS = {
    "forecast": ["race", "forward", "track", "evolution", "horizon"],
    "research": ["how", "benchmark", "limits", "turns", "calendar", "corridor", "model", "daytype",
                 "confidence", "carry", "value", "method"],
}
# Day-type errors sit inside the Model section, so they get no link of their own.
SECTIONS = [s for s in TABS["research"] if s not in ("daytype", "how", "limits")]
ALL_SECTIONS = [s for tab in TABS.values() for s in tab]


def css_vars(c: dict) -> str:
    """CSS variables for style.css from the active design's palette.
    Up is the palette's blue and down its red: both read at 4.5:1 or more as
    text on the page and tile backgrounds in light and dark."""
    return (f":root{{--ink:{c['ink']};--muted:{c['muted']};--grid:{c['grid']};"
            f"--surface:{c['surface']};--bg:{c['bg']};--up:{c['blue']};--down:{c['red']};"
            f"--tint:{c.get('tint', c['surface'])};--teal:{c.get('teal', c['blue'])};"
            f"--amber:{c.get('amber', c['orange'])};--red:{c['red']};}}")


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


# ------------------------------------------------------------ legend
def legend_html(items: list[tuple[str, str, str]], aria: str = "") -> str:
    """Legend chips above a chart. Each item is (label, colour, mark) with mark
    one of line, dash, dot, diamond, band. The mark shape repeats the chart's,
    so a series is not told apart by colour alone."""
    out = []
    for label, colour, mark in items:
        out.append(f'<span class="lg"><span class="lg-mark lg-{mark}" style="--c:{colour}"></span>'
                   f'{html.escape(label)}</span>')
    return f'<div class="legend" role="list" aria-label="{html.escape(aria)}">{"".join(out)}</div>'




# ------------------------------------------------------------ status line
def status_line_html(text: str, late: bool) -> str:
    """The header's one status line, led by a dot: filled while the next run
    is still on time, hollow once it is overdue. The words say which too."""
    cls = "hdr-status late" if late else "hdr-status"
    return f'<p class="{cls}"><span class="dot" aria-hidden="true"></span>{html.escape(text)}</p>'


def later_turns_html(cards: list[dict], max_days: int, lang: str) -> str:
    """Turns beyond the tested horizon on one line: badge, date and kind,
    with the reason the app gives no line for them."""
    s = STRINGS[lang]
    items = []
    for c in cards:
        d = c["date"]
        items.append(f'<span class="badge">{html.escape(s["day_badge"].format(d=c["days"]))}</span>'
                     + html.escape(f'{d.day} {s["months"][d.month - 1]} · {s["turn_" + c["kind"]]}'))
    lead = html.escape(s["later_turns"].format(max=max_days))
    return f'<p class="later-turns">{lead} {" · ".join(items)}</p>'


# ------------------------------------------------------------ model chips
def model_chips_html(chips: list[tuple[str, str, str]], foot: str) -> str:
    """Each model's value for the next print, one chip per model with the
    model's chart colour as a small swatch, then a muted footer line."""
    items = "".join(
        f'<span class="mchip"><span class="sw" style="--c:{c}"></span>'
        f'<span class="mname">{html.escape(name)}</span><span class="mval">{html.escape(v)}</span></span>'
        for name, c, v in chips)
    return f'<div class="mchips">{items}</div><p class="mfoot">{html.escape(foot)}</p>'


def best_rows_html(rows: list[dict], heads: list[str], chip: str) -> str:
    """The which-model-did-best table: a colour swatch per model, the best
    row tinted and marked with a chip, numbers right-aligned."""
    th = "".join(f"<th>{html.escape(h)}</th>" for h in heads)
    body = []
    for r in rows:
        badge = (f'<span class="best-star" aria-hidden="true">★</span>'
                 f'<span class="best-note">({html.escape(chip)})</span>') if r["best"] else ""
        gcls = "up" if str(r["gain"]).startswith("+") else ""
        body.append(
            f'<tr class="{"best" if r["best"] else ""}">'
            f'<td><span class="sw" style="--c:{r["colour"]}"></span>{html.escape(r["name"])}{badge}</td>'
            f'<td>{html.escape(r["mae"])}</td><td>{html.escape(r["bias"])}</td>'
            f'<td>{html.escape(r["worst"])}</td><td>{html.escape(r["closest"])}</td>'
            f'<td class="{gcls}">{html.escape(r["gain"])}</td></tr>')
    return f'<table class="best-table"><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table>'
