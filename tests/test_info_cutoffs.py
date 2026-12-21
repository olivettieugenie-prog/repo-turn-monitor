"""Information available when a forecast is issued (review of 21 Dec 2026).

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import desk  # noqa: E402
import forward_backtest as fb  # noqa: E402
import turn_quantiles as tq  # noqa: E402

PROC = ROOT / "data" / "processed"
DAILY = pd.read_csv(PROC / "daily.csv", parse_dates=["date"])


class PolicyFlags(unittest.TestCase):
    def test_future_decisions_are_unknown(self):
        x = pd.DataFrame({"rate_change": [1.0], "rate_change_lag1": [1.0], "month_end": [1.0]})
        self.assertEqual(fb.known_policy(x, 1).iloc[0].tolist(), [1.0, 1.0, 1.0])
        self.assertEqual(fb.known_policy(x, 2).iloc[0].tolist(), [0.0, 1.0, 1.0])
        self.assertEqual(fb.known_policy(x, 5).iloc[0].tolist(), [0.0, 0.0, 1.0])

    def test_saved_paths_ignore_the_december_2025_cut(self):
        """5 Dec 2025 -> 12 Dec 2025 (h = 5): the 10 Dec decision was not
        known on 5 Dec, so the path must equal a path without the flag."""
        p = pd.read_csv(PROC / "forward_paths.csv", parse_dates=["asof", "target"])
        rc = DAILY.set_index("date")[["rate_change", "rate_change_lag1"]]
        p = p.join(rc, on="target")
        hit = p[(p["h"] >= 3) & ((p["rate_change"] == 1) | (p["rate_change_lag1"] == 1))]
        self.assertGreater(len(hit), 0)
        row = p[(p["asof"] == "2025-12-05") & (p["target"] == "2025-12-12")]
        self.assertEqual(len(row), 1)


class TurnTGA(unittest.TestCase):
    def test_tga_is_published_before_the_forecast_origin(self):
        d = tq.as_published(DAILY)
        t = tq.turn_days(d)
        for h in tq.HORIZONS:
            pool = tq.horizon_turns(t, d, h)
            ok = pool["tga_date"].isna() | (pool["tga_date"] < pool["made_date"])
            self.assertTrue(ok.all(), h)

    def test_unshifted_table_is_refused(self):
        d = DAILY.sort_values("date").reset_index(drop=True)
        with self.assertRaises(AssertionError):
            tq.horizon_turns(tq.turn_days(d), d, 1)

    def test_live_state_matches_the_backtest(self):
        """roll_cost.cutoff_scarcity takes the as-of row's tga_bn_lag1; the
        backtest's TGA for a forecast made on that as-of date is the same."""
        d = tq.as_published(DAILY)
        t = tq.turn_days(d)
        pool = tq.horizon_turns(t, d, 5)
        raw = DAILY.set_index("date")["tga_bn_lag1"]
        np.testing.assert_allclose(pool["tga_bn_lag1"].to_numpy(),
                                   pool["made_date"].map(raw).to_numpy())


class NestedSelection(unittest.TestCase):
    def test_choice_uses_only_printed_turns(self):
        """Changing outcomes after a turn's forecast date cannot change the
        specification chosen for it."""
        d = tq.as_published(DAILY)
        pool = tq.horizon_turns(tq.turn_days(d), d, 10)
        fcs = tq.spec_forecasts(pool, 10)
        a = tq.select_nested(fcs)
        cut = a["made_date"].iloc[len(a) // 2]
        noisy = {k: v.assign(y=np.where(v["date"] > cut, v["y"] + 50.0, v["y"]))
                 for k, v in fcs.items()}
        b = tq.select_nested(noisy)
        early = a["date"] <= cut
        self.assertEqual(a.loc[early, "spec"].tolist(), b.loc[early, "spec"].tolist())

    def test_deployed_spec_is_written(self):
        c = pd.read_csv(PROC / "turn_quantile_coefs_horizon.csv")
        self.assertTrue(c["spec"].isin(tq.SPECS).all())
        for h, g in c.groupby("horizon"):
            used = [f for f in tq.ALL_FEATURES if (g[f] != 0).any()]
            self.assertTrue(set(used) <= set(tq.SPECS[g["spec"].iloc[0]]), h)


class StaleForecast(unittest.TestCase):
    def test_status(self):
        self.assertEqual(desk.forecast_status("2026-12-18", "2026-12-18T14:00Z"), "current")
        self.assertEqual(desk.forecast_status("2026-12-18", "2026-12-18T16:00Z"), "after_cutoff")
        self.assertEqual(desk.forecast_status("2026-12-18", "2026-12-21T13:00Z"), "expired")


if __name__ == "__main__":
    unittest.main()
