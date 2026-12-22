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
from model.factors import validate_profile


class SingleModel(unittest.TestCase):
    def test_all_symbols(self) -> None:
        symbols = available_symbols()
        self.assertEqual(len(symbols), 46)
        self.assertNotIn("BTC", symbols)
        self.assertEqual(MODEL, "hierarchical_multitask")
        probabilities: set[float] = set()
        for symbol in symbols:
            with self.subTest(symbol=symbol):
                p = get_parameters(symbol)
                self.assertEqual(p["symbol"], symbol)
                self.assertEqual(p["source"], "commodity_hierarchical_tick")
                s = make_book(symbol)
                out = predict_distribution(s)
                self.assertEqual(out["metadata"]["direction_mode"], MODEL)
                self.assertEqual(out["metadata"]["parameter_source"], p["source"])
                self.assertEqual(out["metadata"]["sector"], p["sector"])
                self.assertEqual(out["metadata"]["parameter_known"], p["known"])
                u = np.array(out["grid"]["cdf"])
                self.assertEqual((len(u),u[0],u[-1]), (1201,0.,1.))
                self.assertTrue((np.diff(u)>=0).all())
                self.assertAlmostEqual(sum(out["grid"]["bin_prob"]), 1., places=12)
                self.assertAlmostEqual(out["summary"]["prior_mean"], s["forward"], places=8)
                # Reconstruct the logit from the three layers, not the runtime's own delta.
                raw = np.array([*(s["features"][name] for name in p["names"][:-2]),
                                np.log(s["sessions"]), float(s["term"] == "short")], float)
                z = np.nan_to_num((raw-p["mean"])/p["scale"]).clip(-3., 3.)
                delta = np.clip(sum(z @ v for v in p["components"].values()), -.24, .24)
                for layer, weights in p["components"].items():
                    self.assertAlmostEqual(out["audit"]["factors"]["layer_logits"][layer], z @ weights)
                self.assertAlmostEqual(out["metadata"]["delta_logit"], delta, places=12)
                target = expit(logit(out["summary"]["prior_up_prob"]) + delta)
                self.assertAlmostEqual(out["summary"]["up_forward_prob"], target, places=10)
                probabilities.add(out["summary"]["up_forward_prob"])
        self.assertGreater(len(probabilities), 1)

    def test_hierarchical_fits(self) -> None:
        profiles = [get_parameters(s) for s in available_symbols()]
        self.assertEqual(len({tuple(p["weights"]) for p in profiles}), 46)
        self.assertEqual(len({p["known"] for p in profiles}), 1)
        for key in ("names", "mean", "scale"):
            self.assertEqual(len({tuple(p[key]) for p in profiles}), 1)
        market_rows = sum(p["fit"]["rows"] for p in profiles)
        sectors: dict[str, list[float]] = {}
        for p in profiles:
            with self.subTest(symbol=p["symbol"]):
                fit = p["fit"]
                self.assertEqual(fit["market_rows"], market_rows)
                self.assertEqual(p["known"], fit["through"])
                self.assertLessEqual(fit["last_expiry"], p["known"])
                self.assertGreater(fit["settlement_dates"], 0)
                self.assertLessEqual(fit["settlement_dates"], fit["rows"])
                layers = p["components"]
                self.assertEqual(set(layers), {"market", "sector", "product"})
                self.assertEqual(layers["market"], profiles[0]["components"]["market"])
                self.assertEqual(layers["sector"], sectors.setdefault(p["sector"], layers["sector"]))
                combined = np.sum([layers["market"], layers["sector"], layers["product"]], axis=0)
                np.testing.assert_allclose(combined, p["weights"], rtol=0., atol=1e-12)
                self.assertTrue(all(w != 0 for w in p["weights"][22:26]))
        self.assertEqual(len(sectors), 10)
        self.assertEqual(len({tuple(v) for v in sectors.values()}), len(sectors))

    def test_reject_inconsistent_layers(self) -> None:
        profile = get_parameters("AU")
        profile["components"]["sector"][0] += 0.01
        with self.assertRaises(ValueError):
            validate_profile("AU", profile)
        with self.assertRaises(ValueError):
            validate_profile("AU", dict(get_parameters("AU"), source="other"))

    def test_daily_information_set(self) -> None:
        bars = [dict(d=f"2026-03-{day:02d}",o=100+day,h=102+day,l=99+day,c=101+day,
                     v=500,p=1000,s=100+day) for day in range(1,24)]
        cut = 20260322
        before = futures_features("AU","AU2606",{"AU2606": bars[:-1]},cut)
        self.assertEqual(before, futures_features("AU","AU2606",{"AU2606": bars},cut))
        self.assertAlmostEqual(before["tsmom_5"],np.log(123/118))
        self.assertIsNone(before["cs_carry_rank"])
        legacy = before.copy()
        legacy.pop("carry_roll_yield")
        self.assertEqual(factor_adjustment("AU",legacy,10,"main"),
                         factor_adjustment("AU",before,10,"main"))
        higher = [dict(b,c=b["c"]+1) for b in bars]
        own = {"AU2606":bars,"AU2608":higher}
        peer = {"AG2606":higher,"AG2608":bars}
        observed = futures_features("AU","AU2608",own,cut,peers={"AG":peer})
        self.assertIsNone(observed["carry"])
        self.assertAlmostEqual(observed["carry_roll_yield"],6*np.log(123/124))
        self.assertEqual(observed["cs_carry_rank"],-.5)
        peer["AG2606"][-1]["c"] = 1e6
        self.assertEqual(observed,futures_features("AU","AU2608",own,cut,peers={"AG":peer}))
        stale = {k:v[:-2] for k,v in peer.items()}
        self.assertIsNone(futures_features("AU","AU2608",own,cut,peers={"AG":stale})["cs_carry_rank"])
        with self.assertRaises(ValueError):
            futures_features("AU","AU2606",{"AU2606": bars, "AG2606": bars},cut)
        with self.assertRaises(ValueError):
            futures_features("AU","AU2606",{"AU2606": bars},20260501)

    def test_unsupported_symbol(self) -> None:
        with self.assertRaises(ValueError):
            get_parameters("BTC")
        with self.assertRaises(ValueError):
            predict_distribution(dict(make_book(), symbol="BTC", future="BTC"))

    def test_vintages(self) -> None:
        s = make_book()
        self.assertEqual(s["feature_cut"], get_parameters("AU")["known"])
        earlier = make_book(asof=datetime.fromisoformat(s["asof"]) - timedelta(days=1))
        for bad in (earlier, dict(s, known_at=s["asof"]), dict(s, features_known_at=s["asof"]),
                    dict(s, daily_known_at="2021-01-01T14:55:00+08:00"),
                    dict(s, feature_cut=20200101), dict(s, future="OTHER.XX2701"),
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
        self.assertEqual(factor_adjustment("AU", empty, 3, "short")["delta_logit"], 0.)
        s = make_book()
        out = predict_distribution(dict(s, features=empty))
        self.assertEqual(out["audit"]["factors"]["status"], "missing_factors")
        self.assertEqual(out["summary"]["up_forward_prob"], out["summary"]["prior_up_prob"])
        for features in ({}, dict(empty, tsmom_5=float("nan")), dict(empty, extra=0.)):
            with self.assertRaises(ValueError):
                predict_distribution(dict(s, features=features))
        with self.assertRaises(ValueError):
            predict_distribution(dict(s,term="short"))
        expiry = datetime.fromisoformat(s["asof"]) + timedelta(days=4)
        short = dict(s,term="short",sessions=4,expiry=expiry.isoformat())
        gated = predict_distribution(short)
        self.assertEqual(gated['audit']['factors']['status'], 'short_gated')
        self.assertNotEqual(gated['audit']['factors']['raw_delta_logit'], 0.)
        self.assertEqual(gated['metadata']['delta_logit'], 0.)
        self.assertEqual(gated['metadata']['tilt'], 'none')
        self.assertEqual(gated['metadata']['measure'], 'risk_neutral_vwap')
        self.assertEqual(gated['grid'], predict_distribution(dict(short, features=empty))['grid'])
        self.assertAlmostEqual(gated['summary']['mean'], short['forward'], places=11)
        main = dict(short, term='main', expiry=(expiry + timedelta(days=1)).isoformat())
        self.assertTrue(predict_distribution(main)['metadata']['directional_adjustment'])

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
