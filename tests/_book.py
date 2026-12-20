"""Build a small, consistent option chain for model and CLI tests."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import log
from typing import Any

from scipy.special import ndtr

from model import get_parameters


def make_book(symbol: str = "AU", *, asof: datetime | None = None) -> dict[str, Any]:
    profile = get_parameters(symbol)
    if asof is None:
        known = datetime.strptime(str(profile["known"]), "%Y%m%d")
        asof = known.replace(hour=6, minute=55, tzinfo=timezone.utc) + timedelta(days=1)
    seen = asof - timedelta(seconds=1)
    cutoff = asof - timedelta(days=1)
    forward, discount, sd = 100., .99, .1
    quotes = []
    for strike in (95., forward, 105.):
        d = log(forward / strike) / sd + sd / 2
        for side, sign in (("C", 1), ("P", -1)):
            # Price both sides from the same lognormal law to preserve parity.
            mid = float(discount * sign * (forward * ndtr(sign*d) - strike * ndtr(sign*(d-sd))))
            quotes.append(dict(side=side, strike=strike, bid=mid*.99, ask=mid*1.01, known_at=seen.isoformat()))
    features: dict[str, float | None] = dict.fromkeys(profile["names"][:-2])
    features.update(tsmom_5=.03, tsmom_20=.05, vol_oi_ratio=1.)
    return dict(
        symbol=symbol, future=symbol+(asof+timedelta(days=60)).strftime("%y%m"), asof=asof.isoformat(),
        expiry=(asof+timedelta(days=30)).isoformat(), term="main", sessions=22,
        known_at=seen.isoformat(), rate_known_at=cutoff.isoformat(), daily_known_at=cutoff.isoformat(),
        features_known_at=cutoff.isoformat(), feature_cut=int(cutoff.strftime("%Y%m%d")),
        forward=forward, discount=discount, sd=sd, quotes=quotes, features=features,
    )
