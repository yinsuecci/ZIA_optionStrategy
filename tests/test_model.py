"""End-to-end checks for the single released model, offline only."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import (MODEL, available_symbols, factor_adjustment, futures_features,
                   get_parameters, predict_distribution, price_event)
from _book import make_book


class SingleModel(unittest.TestCase):
    def test_all_symbols(self) -> None:
        symbols = available_symbols()
        self.assertEqual(len(symbols), 47)
        self.assertIn("BTC", symbols)
        self.assertEqual(MODEL, "extended_global")
        probabilities: set[float] = set()
        for symbol in symbols:
            with self.subTest(symbol=symbol):
                p = get_parameters(symbol)
                self.assertEqual(p["symbol"], symbol)
                if symbol != "BTC":
                    self.assertEqual(p["source"], "commodity_independent_tick")
                s = make_book(symbol)
                out = predict_distribution(s)
                self.assertEqual(out["metadata"]["direction_mode"], MODEL)
                self.assertEqual(out["metadata"]["parameter_source"], p["source"])
                u = np.array(out["grid"]["cdf"])
                self.assertEqual((len(u),u[0],u[-1]), (1201,0.,1.))
                self.assertTrue((np.diff(u)>=0).all())
                self.assertAlmostEqual(sum(out["grid"]["bin_prob"]), 1., places=12)
                self.assertAlmostEqual(out["summary"]["prior_mean"], s["forward"], places=8)
                a = out["audit"]
                target = expit(logit(a["threshold_prior_up"])+out["metadata"]["delta_logit"])
                self.assertAlmostEqual(a["threshold_posterior_up"],target,places=10)
                if symbol != "BTC":
                    probabilities.add(out["summary"]["up_forward_prob"])
        self.assertGreater(len(probabilities), 1)

    def test_independent_fits(self) -> None:
        profiles = [get_parameters(s) for s in available_symbols() if s != "BTC"]
        self.assertEqual(len(profiles), 46)
        for key in ("weights","mean","scale"):
            self.assertEqual(len({tuple(p[key]) for p in profiles}), 46)
        for p in profiles:
            with self.subTest(symbol=p["symbol"]):
                fit = p["fit"]
                self.assertTrue(all(c[:-4] == p["symbol"] for c in fit["dated_contracts"]))
                self.assertEqual(fit["contracts"], len(set(fit["dated_contracts"])))
                self.assertEqual(p["known"], fit["through"])
                self.assertLess(fit["last"], fit["last_expiry"])
                self.assertLessEqual(fit["last_expiry"], p["known"])
                self.assertGreater(fit["origins"], 0)
                self.assertLessEqual(fit["origins"], fit["rows"])
                self.assertEqual(fit["rows"], sum(fit["clocks"].values()))
                self.assertEqual(p["weights"][22:25], [0.,0.,0.])

    def test_daily_information_set(self) -> None:
        bars = [dict(d=f"2026-03-{day:02d}",o=100+day,h=102+day,l=99+day,c=101+day,
                     v=500,p=1000,s=100+day) for day in range(1,24)]
        cut = 20260322
        before = futures_features("AU","AU2606",{"AU2606": bars[:-1]},cut)
        self.assertEqual(before, futures_features("AU","AU2606",{"AU2606": bars},cut))
        self.assertAlmostEqual(before["tsmom_5"],np.log(123/118))
        self.assertIsNone(before["cs_carry_rank"])
        with self.assertRaises(ValueError):
            futures_features("AU","AU2606",{"AU2606": bars, "AG2606": bars},cut)
        with self.assertRaises(ValueError):
            futures_features("AU","AU2606",{"AU2606": bars},20260501)

    def test_btc_horizon_policy(self) -> None:
        s = make_book("BTC")
        self.assertEqual(predict_distribution(s)["audit"]["factors"]["status"],"active")
        for h in (1,7):
            expiry = datetime.fromisoformat(s["asof"].replace("Z","+00:00"))+timedelta(days=h)
            short = dict(s, term="short", sessions=h, expiry=expiry.isoformat(), future="BTC")
            out = predict_distribution(short)
            self.assertEqual(out["audit"]["factors"]["status"],"disabled_horizon")
            self.assertEqual(out["metadata"]["delta_logit"], 0.)
            self.assertEqual(out["summary"]["up_forward_prob"],out["summary"]["prior_up_prob"])
        for bad in (dict(s, sessions=10),dict(s, expiry=s["asof"]),dict(s, spot=-1)):
            with self.assertRaises(ValueError):
                predict_distribution(bad)

    def test_vintages(self) -> None:
        for symbol in ("AU","BTC"):
            s = make_book(symbol)
            for bad in (dict(s, known_at=s["asof"]),dict(s, features_known_at=s["asof"]),
                        dict(s, daily_known_at="2021-01-01T14:55:00+08:00"),
                        dict(s, feature_cut=20200101),dict(s, future="OTHER.XX2701"),
                        dict(s, model_config={"direction_mode":"other"})):
                with self.assertRaises(ValueError):
                    predict_distribution(bad)

    def test_factors(self) -> None:
        p = get_parameters("au")
        p["weights"][0] = 99.
        self.assertNotEqual(get_parameters("AU")["weights"][0],99.)
        for key in ("../AU","", "ETH"):
            with self.assertRaises(ValueError):
                get_parameters(key)
        empty = dict.fromkeys(p["names"][:-2])
        self.assertEqual(factor_adjustment("AU",empty,3,"short")["delta_logit"],0.)
        s = make_book()
        with self.assertRaises(ValueError):
            predict_distribution(dict(s,term="short"))
        expiry = datetime.fromisoformat(s["asof"]) + timedelta(days=4)
        short = dict(s,term="short",sessions=4,expiry=expiry.isoformat())
        self.assertEqual(predict_distribution(short)["metadata"]["term"], "short")

    def test_numerics(self) -> None:
        s = make_book()
        out = predict_distribution(s)
        quotes = [dict(q,bid=q["bid"]*.95,ask=q["ask"]*.95) for q in s["quotes"]]
        other = predict_distribution(dict(s,quotes=quotes,discount=s["discount"]*.95))
        np.testing.assert_allclose(out["grid"]["cdf"],other["grid"]["cdf"],atol=1e-9)
        chain = {(r["side"],r["strike"]):r["model_fair_value"] for r in out["option_valuation"]}
        for strike in {q["strike"] for q in s["quotes"]}:
            self.assertAlmostEqual(chain["C",strike]-chain["P",strike],
                                   s["discount"]*(out["summary"]["mean"]-strike),places=10)
        with self.assertRaises(ValueError):
            price_event(np.array([1,2,3]), np.array([0,1.1,1]), {"above":2})


if __name__ == "__main__":
    unittest.main()
