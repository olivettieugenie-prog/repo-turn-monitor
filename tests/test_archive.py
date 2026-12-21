"""Forward-path archive, issue time against print time, the confidence label,
and the Track record tab that shows them.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

os.environ.setdefault("REPO_DAILY_URL", "https://example.invalid/daily.csv")
os.environ.setdefault("REPO_SRF_URL", "https://example.invalid/srf_takeup.csv")
os.environ.setdefault("REPO_SRF_LOCAL", str(Path(__file__).resolve().parent / "no_srf.csv"))
os.environ.setdefault("REPO_DAILY_LOCAL", str(Path(__file__).resolve().parent / "no_daily.csv"))
os.environ.setdefault("REPO_ARCHIVE_URL", "https://example.invalid/forward_archive.csv")
os.environ.setdefault("REPO_ARCHIVE_LOCAL", str(Path(__file__).resolve().parent / "no_archive.csv"))
# Render the three pages in one run, so whole-app checks see every section.
os.environ.setdefault("REPO_PAGE", "all")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import archive  # noqa: E402
import confidence  # noqa: E402
import desk  # noqa: E402
import roll_cost  # noqa: E402
from i18n import LANGS, STRINGS  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
ARCH = pd.read_csv(FIX / "forward_archive.csv")
DAILY_TAIL = pd.read_csv(FIX / "daily_live_tail.csv", parse_dates=["date"])


class ArchiveTest(unittest.TestCase):
    def test_merge_keeps_one_row_per_run_and_horizon(self):
        a = ARCH.head(10)
        m = archive.merge(a, a.copy())
        self.assertEqual(len(m), len(a.drop_duplicates(archive.KEY)))
        self.assertTrue(m["run_time_utc"].is_monotonic_increasing)

    def test_archive_rows_are_never_replaced(self):
        a = ARCH.head(10)
        b = a.copy()
        b["forecast_bp"] = b["forecast_bp"] + 5.0      # a rerun with other numbers
        m = archive.merge(a, b)
        self.assertTrue(np.allclose(m["forecast_bp"].to_numpy(),
                                    a.sort_values(archive.KEY)["forecast_bp"].to_numpy()))

    def test_provenance_columns(self):
        p = archive.provenance("live")
        self.assertEqual(set(p), set(archive.PROVENANCE))
        self.assertEqual(p["q_source"], "live")
        self.assertEqual(len(p["coefs_hash"]), 12)

    def test_score_joins_the_print(self):
        s = archive.score(ARCH, DAILY_TAIL)
        nov30 = s[s["date"] == pd.Timestamp("2026-11-30")]
        d = DAILY_TAIL.set_index("date").loc[pd.Timestamp("2026-11-30")]
        self.assertTrue((nov30["realised_top_bp"] == d["spread_hi_bp"]).all())
        # scored against the base stored with each forecast, as the backtest does
        self.assertTrue(np.allclose(nov30["realised_dev_bp"],
                                    (d["spread_hi_bp"] - nov30["base_bp"]).clip(-25, 25)))

        q = nov30.dropna(subset=["q90_bp"])
        self.assertTrue(((q["realised_top_bp"] <= q["q90_bp"]) == (q["below_q90"] == 1)).all())
        # an upcoming day stays unscored
        self.assertTrue(s[s["date"] == pd.Timestamp("2026-12-31")]["realised_dev_bp"].isna().all())

    def test_sofr_error_against_the_implied_level(self):
        tail = DAILY_TAIL.assign(target_hi=3.75)
        s = archive.score(ARCH, tail)
        r = s.dropna(subset=["sofr_err_bp"]).iloc[0]
        d = tail.set_index("date").loc[r["date"]]
        self.assertAlmostEqual(r["sofr_err_bp"],
                               100 * (3.75 + d["spread_hi_bp"] / 100 - r["implied_sofr_pct"]))

    def test_naive_is_the_deviation_on_the_as_of_date(self):
        s = archive.score(ARCH, DAILY_TAIL)
        r = s.dropna(subset=["naive_bp"]).iloc[0]
        dev = DAILY_TAIL.set_index("date").loc[r["as_of_date"], "dev_bp"]
        self.assertAlmostEqual(r["naive_bp"], float(np.clip(dev, -25, 25)))

    def test_by_horizon(self):
        s = archive.score(ARCH, DAILY_TAIL)
        hz = archive.by_horizon(s)
        self.assertEqual(list(hz["h_lo"]), sorted(hz["h_lo"]))
        g = archive.latest_per_day(s).dropna(subset=["realised_dev_bp"])
        self.assertEqual(int(hz["n"].sum()), len(g[g["h"] <= 20]))
        r = hz.iloc[0]
        self.assertAlmostEqual(r["gain_vs_naive"], 1 - r["mae_bp"] / r["mae_naive_bp"])

    def test_quantiles_only_on_month_and_quarter_ends(self):
        fwd = pd.read_csv(FIX / "forward.csv")
        daily = pd.read_csv(ROOT / "data" / "processed" / "daily.csv", parse_dates=["date"])
        out = archive.turn_quantile_cols(fwd, daily, None)
        kind = out["kind"].fillna("")
        st = roll_cost.build_state(daily, None)
        near = out["date"].map(lambda d: roll_cost.tested(roll_cost.days_until(st, d)))
        turn = kind.isin(archive.TURN_KINDS)
        self.assertTrue(out.loc[turn & near, "q90_bp"].notna().all())
        self.assertTrue(out.loc[~turn | ~near, "q90_bp"].isna().all())   # untested: no line
        for i in out.index[turn & near]:
            q = roll_cost.turn_quantiles(pd.read_csv(ROOT / "data" / "processed" /
                                                     "turn_quantile_coefs_horizon.csv"),
                                         kind[i], st.scarcity, st.base_bp,
                                         roll_cost.days_until(st, out.at[i, "date"]),
                                         roll_cost.median_policy())
            self.assertAlmostEqual(out.at[i, "q90_bp"], q["q90"])

    def test_line_within_tested_horizon(self):
        """A turn 10 settlement days after the data gets its calibrated line."""
        daily = pd.read_csv(ROOT / "data" / "processed" / "daily.csv", parse_dates=["date"])
        st = roll_cost.build_state(daily, None)
        fwd = pd.DataFrame({"h": [1], "date": ["2026-10-30"], "kind": ["month-end"]})
        out = archive.turn_quantile_cols(fwd, daily, None)
        self.assertTrue(roll_cost.tested(roll_cost.days_until(st, "2026-10-30")))
        self.assertTrue(out["q90_bp"].notna().all())
        self.assertFalse(roll_cost.tested(roll_cost.MAX_TESTED_DAYS + 1))

    def test_append_creates_then_extends(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            fwd = pd.read_csv(FIX / "forward.csv")
            fwd.to_csv(t / "forward.csv", index=False)
            pd.read_csv(ROOT / "data" / "processed" / "daily.csv").to_csv(t / "daily.csv",
                                                                         index=False)
            a1 = archive.append(t / "forward.csv", t / "arch.csv", t / "daily.csv", t / "none.csv")
            self.assertEqual(len(a1), len(fwd))
            fwd.assign(run_time_utc="2026-11-11T14:40:00Z").to_csv(t / "forward.csv", index=False)
            a2 = archive.append(t / "forward.csv", t / "arch.csv", t / "daily.csv", t / "none.csv")
            self.assertEqual(len(a2), 2 * len(fwd))


class PrintTimeTest(unittest.TestCase):
    def test_print_time_follows_new_york_daylight_saving(self):
        self.assertEqual(desk.print_time_utc("2026-12-01"), pd.Timestamp("2026-12-02 13:00", tz="UTC"))
        self.assertEqual(desk.print_time_utc("2026-07-01"), pd.Timestamp("2026-07-02 12:00", tz="UTC"))
        # Friday's SOFR prints on Monday
        self.assertEqual(desk.print_time_utc("2026-12-04"), pd.Timestamp("2026-12-07 13:00", tz="UTC"))

    def test_issued_before_print(self):
        self.assertTrue(desk.issued_before_print("2026-12-01T04:57:08Z", "2026-11-30"))
        self.assertTrue(desk.issued_before_print("2026-12-02T12:38:24Z", "2026-12-01"))
        self.assertFalse(desk.issued_before_print("2026-12-02T13:05:00Z", "2026-12-01"))

    def test_wilson(self):
        lo, hi = desk.wilson(16, 20)
        self.assertAlmostEqual(lo, 0.584, places=3)
        self.assertAlmostEqual(hi, 0.919, places=3)


class ConfidenceTest(unittest.TestCase):
    def test_levels_use_only_the_250_days_before(self):
        rng = np.random.default_rng(0)
        sp = pd.Series(rng.gamma(1.0, 0.3, 700))
        confidence.check_no_lookahead(sp)
        lv = confidence.walk_levels(sp)
        self.assertTrue(lv["level"].iloc[:confidence.BURN].isna().all())
        i = 600
        t1, t2 = confidence.thresholds(sp.iloc[:i].to_numpy())
        a, b = np.quantile(sp.iloc[i - 250:i], (1 / 3, 2 / 3))
        self.assertAlmostEqual(t1, a)
        self.assertAlmostEqual(t2, b)
        self.assertEqual(lv["level"].iloc[i], confidence.level_of(sp.iloc[i], t1, t2))

    def test_spread_is_the_standard_deviation_of_three_forecasts(self):
        f = pd.DataFrame({"naive": [1.0], "ar1": [1.0], "two_stage": [0.623976]})
        self.assertAlmostEqual(float(confidence.spread(f).iloc[0]),
                               float(np.std([1.0, 1.0, 0.623976], ddof=1)))

    def test_committed_summary_matches_levels(self):
        proc = ROOT / "data" / "processed"
        lv = pd.read_csv(proc / "confidence_levels.csv")
        summ = pd.read_csv(proc / "confidence_summary.csv").set_index(["group", "level"])
        self.assertEqual(int(summ.loc[("all", "high"), "n"]), int((lv["level"] == "high").sum()))
        a = summ.xs("all")
        self.assertLess(a.loc["high", "mae_bp"], a.loc["medium", "mae_bp"])
        self.assertLess(a.loc["medium", "mae_bp"], a.loc["low", "mae_bp"])


class TrackTabTest(unittest.TestCase):
    KEYS = ("REPO_LIVE_URL", "REPO_LIVE_LOCAL", "REPO_TODAY", "REPO_FORWARD_URL",
            "REPO_FORWARD_LOCAL", "REPO_ARCHIVE_URL", "REPO_ARCHIVE_LOCAL")

    def setUp(self):
        from test_desk import make_log
        self.saved = {k: os.environ.get(k) for k in self.KEYS}
        self.tmp = tempfile.TemporaryDirectory()
        log = make_log(25, 22)
        log.to_csv(Path(self.tmp.name) / "log.csv", index=False)
        os.environ.update(
            REPO_LIVE_URL="https://example.invalid/x.csv",
            REPO_LIVE_LOCAL=str(Path(self.tmp.name) / "log.csv"),
            REPO_TODAY="2026-11-30",
            REPO_FORWARD_URL="https://example.invalid/forward.csv",
            REPO_FORWARD_LOCAL=str(FIX / "forward.csv"),
            REPO_ARCHIVE_URL="https://example.invalid/forward_archive.csv",
            REPO_ARCHIVE_LOCAL=str(FIX / "forward_archive.csv"))

    def tearDown(self):
        for k, v in self.saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        self.tmp.cleanup()

    def test_track_tab_renders(self):
        from streamlit.testing.v1 import AppTest
        for lang in LANGS:
            with self.subTest(lang=lang):
                T = STRINGS[lang]
                at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
                at.run()
                if lang != "en":
                    at.segmented_control(key="lang").set_value(lang).run()
                self.assertEqual(len(at.exception), 0, at.exception)
                labels = [m.label for m in at.metric]
                # Three tiles since the declutter pass: gain and bias sit in a caption.
                for k in ("trk_k_hit", "trk_k_mae", "trk_k_ready"):
                    self.assertIn(T[k], labels)
                self.assertEqual(len(at.download_button), 0)   # tables carry their own download icon
                self.assertEqual(at.selectbox(key="evo_turn").value, 0)
                htmls = " ".join(h.proto.body for h in at.html)
                self.assertIn('class="turn-cards"', htmls)
                # the period filter narrows the table
                n_all = len(at.dataframe[[d.value.columns[0] for d in at.dataframe].index(
                    T["tr_target"])].value)
                at.segmented_control(key="trk_period").set_value("p7").run()
                n7 = len(at.dataframe[[d.value.columns[0] for d in at.dataframe].index(
                    T["tr_target"])].value)
                self.assertLess(n7, n_all)



class PagesTest(unittest.TestCase):
    """Each page renders only its own sections, as the reference site does."""

    def test_each_page_is_isolated(self):
        import dashboard as db
        from streamlit.testing.v1 import AppTest
        saved = os.environ.get("REPO_PAGE")
        try:
            for page, sections in db.TABS.items():
                with self.subTest(page=page):
                    os.environ["REPO_PAGE"] = page
                    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
                    at.run()
                    self.assertEqual(len(at.exception), 0, at.exception)
                    # "best" (which model did best) shows only when a live log
                    # with scored days loads, so it is not part of the fixed list.
                    anchors = [h.proto.anchor for h in at.subheader
                               if h.proto.anchor and h.proto.anchor != "best"]
                    self.assertEqual(anchors, sections)
        finally:
            os.environ["REPO_PAGE"] = saved if saved is not None else "all"

    def test_no_confidence_label_outside_research(self):
        import dashboard as db
        from streamlit.testing.v1 import AppTest
        saved = os.environ.get("REPO_PAGE")
        try:
            for page in ("forecast",):
                os.environ["REPO_PAGE"] = page
                at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
                at.run()
                text = " ".join([m.label for m in at.metric] + [c.value for c in at.caption])
                for lv in ("high", "medium", "low"):
                    self.assertNotIn(STRINGS["en"][f"conf_{lv}"] + " confidence", text)
                self.assertNotIn("Confidence:", text)
        finally:
            os.environ["REPO_PAGE"] = saved if saved is not None else "all"


if __name__ == "__main__":
    unittest.main()
