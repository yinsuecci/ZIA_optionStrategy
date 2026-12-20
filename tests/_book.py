"""Build a small, consistent option chain for model and CLI tests."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import log
from typing import Any

from scipy.special import ndtr

from model import get_parameters


def make_book(symbol: str = "AU") -> dict[str, Any]:
    btc = symbol == "BTC"
    asof = datetime(2027, 1, 4, 8, tzinfo=timezone.utc)
    if not btc:
        asof = asof.replace(hour=6, minute=55)
    seen = asof - timedelta(seconds=1)
    cutoff = seen if btc else asof - timedelta(days=1)
    forward, discount, sd = 100., .99, .1
    quotes = []
    for strike in (95., forward, 105.):
        d = log(forward / strike) / sd + sd / 2
        for side, sign in (("C", 1), ("P", -1)):
            # Price both sides from the same lognormal law to preserve parity.
            mid = float(discount * sign * (forward * ndtr(sign*d) - strike * ndtr(sign*(d-sd))))
            quotes.append(dict(side=side, strike=strike, bid=mid*.99, ask=mid*1.01, known_at=seen.isoformat()))
    features: dict[str, float | None] = dict.fromkeys(get_parameters(symbol)["names"][:-2])
    if btc:
        features.update(mom_1d=.01, mom_7d=.02, rv_7d=.5)
    else:
        features.update(tsmom_5=.03, tsmom_20=.05, vol_oi_ratio=1.)
    return dict(
        symbol=symbol, future=symbol if btc else symbol+"2703", asof=asof.isoformat(),
        expiry=(asof+timedelta(days=30)).isoformat(), term="main", sessions=30 if btc else 22,
        known_at=seen.isoformat(), rate_known_at=cutoff.isoformat(), daily_known_at=cutoff.isoformat(),
        features_known_at=cutoff.isoformat(), feature_cut=int(cutoff.strftime("%Y%m%d")),
        forward=forward, discount=discount, sd=sd, quotes=quotes, features=features,
        **({"spot": forward-1} if btc else {}),
    )
