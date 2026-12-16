"""Second UI pass after the reference site (16 Dec 2026): chips, legend,
error box, run status, D+n badges, and the forward chart's run picker with
its table.

    python -m unittest tests.test_ui_pass -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
FIX = ROOT / "tests" / "fixtures"

os.environ.setdefault("REPO_DAILY_URL", "https://example.invalid/daily.csv")
os.environ.setdefault("REPO_DAILY_LOCAL", str(ROOT / "tests" / "no_daily.csv"))
os.environ.setdefault("REPO_SRF_URL", "https://example.invalid/srf_takeup.csv")
os.environ.setdefault("REPO_SRF_LOCAL", str(ROOT / "tests" / "no_srf.csv"))
os.environ.setdefault("REPO_PAGE", "all")

import pandas as pd  # noqa: E402

import dashboard as db  # noqa: E402
from i18n import LANGS, STRINGS  # noqa: E402


class Pieces(unittest.TestCase):
    def test_gain_box_says_the_direction_in_words(self):
        better = db.gain_html("Mean error", "1.46", "bp", "Naive: 1.58 bp · 8% less error", "x", True)
        worse = db.gain_html("Mean error", "1.70", "bp", "Naive: 1.58 bp · 8% more error", "x", False)
        self.assertIn('class="g-line up"', better)
        self.assertIn("less error", better)
        self.assertIn('class="g-line down"', worse)
        self.assertIn("more error", worse)

    def test_status_marks_done_and_pending(self):
        h = db.status_html([{"label": "A", "detail": "a", "ok": True},
                            {"label": "B", "detail": "b", "ok": False}])
        self.assertEqual(h.count('class="ok"'), 1)
        self.assertEqual(h.count('class="wait"'), 1)

    def test_legend_repeats_the_mark_shape(self):
        h = db.legend_html([("x", "#000", "dash"), ("y", "#111", "diamond")], "chart")
        self.assertIn("lg-dash", h)
        self.assertIn("lg-diamond", h)

    def test_escaping(self):
        self.assertNotIn("<b>", db.chips_html(["<b>"]))
        self.assertNotIn("<b>", db.lead_html("<b>"))

    def test_badge_on_upcoming_cards_only(self):
        cards = [{"date": pd.Timestamp("2026-11-30"), "kind": "month-end", "printed_bp": 3.0,
                  "q90_bp": 6.2},
                 {"date": pd.Timestamp("2027-01-29"), "kind": "month-end", "days": 31,
                  "q90_bp": 8.1, "sofr_pct": 4.33}]
        for lang in LANGS:
            h = db.turn_cards_html(cards, lang)
            self.assertEqual(h.count('class="badge"'), 1)
            self.assertIn(STRINGS[lang]["day_badge"].format(d=31), h)


class ForwardRunPicker(unittest.TestCase):
    """An earlier run from the archive replaces the latest path in the chart
    and the table; the table keeps one row per day of that run."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        fwd = pd.read_csv(FIX / "forward.csv")
        fwd["as_of_date"] = "2026-11-25"
        self.fwd = Path(self.tmp.name) / "forward.csv"
        fwd.to_csv(self.fwd, index=False)
        self.saved = {k: os.environ.get(k) for k in
                      ("REPO_FORWARD_URL", "REPO_FORWARD_LOCAL", "REPO_ARCHIVE_URL",
                       "REPO_ARCHIVE_LOCAL", "REPO_LIVE_URL", "REPO_LIVE_LOCAL", "REPO_TODAY")}
        os.environ.update(REPO_FORWARD_URL="https://example.invalid/f.csv",
                          REPO_FORWARD_LOCAL=str(self.fwd),
                          REPO_ARCHIVE_URL="https://example.invalid/a.csv",
                          REPO_ARCHIVE_LOCAL=str(FIX / "forward_archive.csv"),
                          REPO_LIVE_URL="https://example.invalid/x.csv",
                          REPO_LIVE_LOCAL=str(Path(self.tmp.name) / "none.csv"),
                          REPO_TODAY="2026-11-25")

    def tearDown(self):
        for k, v in self.saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        self.tmp.cleanup()

    def test_past_run(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.run()
        self.assertEqual(len(at.exception), 0, at.exception)
        T = STRINGS["en"]
        box = at.selectbox(key="fwd_run")
        self.assertEqual(box.value, "latest")
        self.assertGreater(len(box.options), 1)
        table = lambda: next(d.value for d in at.dataframe  # noqa: E731
                             if d.value.columns[0] == T["fwd_c_day"])
        self.assertEqual(len(table()), len(pd.read_csv(self.fwd)))
        past = "2026-11-20"
        box.set_value(past).run()
        self.assertEqual(len(at.exception), 0, at.exception)
        arch = pd.read_csv(FIX / "forward_archive.csv")
        run = arch[arch["as_of_date"] == past]
        run = run[run["run_time_utc"] == run["run_time_utc"].max()]
        self.assertEqual(len(table()), len(run))
        self.assertEqual(table().iloc[0][T["fwd_c_day"]], f"D+{run['h'].min()}")
        # The toggle hides the turn bars without breaking the page.
        at.toggle(key="fwd_ranges").set_value(False).run()
        self.assertEqual(len(at.exception), 0, at.exception)


if __name__ == "__main__":
    unittest.main()
