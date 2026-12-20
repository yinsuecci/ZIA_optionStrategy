"""Fit BTC direction against daily delivery prices, without an option-book history.

Use --hourly for an hourly BTC spot CSV (open_time, close_time, close), and
--delivery for a JSON array of {date, delivery_price} records. Both are local.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr


ROOT = Path(__file__).resolve().parents[1]
NAMES = ("mom_1d", "mom_7d", "rv_7d", "log_h", "is_short")
HORIZONS = (1, 7, 30)
SPLIT = date(2025, 1, 1)
UTC = timezone.utc
ISSUE = time(8, tzinfo=UTC)
HOUR = timedelta(hours=1)
L2 = 0.10
Vector = NDArray[np.float64]


def _utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware")
    return value.astimezone(UTC)


def _price(value: str | float) -> float:
    price = float(value)
    if not math.isfinite(price) or price <= 0:
        raise ValueError("expected a finite, positive BTC price")
    return price


def _hourly(path: Path, until: datetime | None = None) -> dict[datetime, float]:
    closes: dict[datetime, float] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            start = _utc(datetime.fromisoformat(row["open_time"]))
            end = start + HOUR
            if until is not None and end > until:
                continue
            closed = _utc(datetime.fromisoformat(row["close_time"]))
            if start.minute or start.second or start.microsecond or not start < closed < end:
                raise ValueError(f"invalid hourly interval at {start}")
            if end in closes:
                raise ValueError(f"duplicate hourly bar at {start}")
            closes[end] = _price(row["close"])
    if not closes:
        raise ValueError("no closed hourly bars")
    return closes


def _deliveries(path: Path) -> dict[date, float]:
    prices: dict[date, float] = {}
    for row in json.loads(path.read_text(encoding="utf-8-sig")):
        day = date.fromisoformat(row["date"])
        if day in prices:
            raise ValueError(f"duplicate delivery at {day}")
        prices[day] = _price(row["delivery_price"])
    return prices


def _factors(closes: dict[datetime, float], asof: datetime) -> tuple[float, ...]:
    # Exact hour keys: a missing candle invalidates the window, never extend it.
    levels = np.log([closes[asof - i * HOUR] for i in range(168, -1, -1)])
    returns = np.diff(levels)
    return (
        float(levels[-1] - levels[-25]),
        float(levels[-1] - levels[0]),
        math.sqrt(float(returns @ returns) * 365.0 / 7.0),
    )


def btc_features(hourly_path: Path, asof: datetime) -> dict[str, float]:
    """Return the three user-supplied BTC factors at 08:00 UTC, not term inputs."""
    asof = _utc(asof)
    if asof.timetz() != ISSUE:
        raise ValueError("BTC features require an 08:00 UTC asof")
    try:
        values = _factors(_hourly(hourly_path, asof), asof)
    except KeyError as exc:
        raise ValueError(f"missing hourly data or column: {exc}") from exc
    return dict(zip(NAMES[:-2], values, strict=True))


@dataclass(frozen=True)
class Observation:
    origin: date
    days: int
    factors: tuple[float, ...]
    offset: float
    up: int

    @property
    def expiry(self) -> date:
        return self.origin + timedelta(days=self.days)


def _samples(closes: dict[datetime, float], prices: dict[date, float]) -> list[Observation]:
    rows: list[Observation] = []
    for asof in sorted(closes):
        if asof.timetz() != ISSUE:
            continue
        try:
            factors = _factors(closes, asof)
        except KeyError:
            continue
        origin = asof.date()
        for days in HORIZONS:
            price = prices.get(origin + timedelta(days=days))
            if price is None:
                continue
            # Driftless lognormal proxy with spot as forward; no option quotes.
            half_vol = 0.5 * factors[2] * math.sqrt(days / 365.0)
            offset = float(log_ndtr(-half_vol) - log_ndtr(half_vol))
            x = (*factors, math.log(days), float(days <= 7))
            rows.append(Observation(origin, days, x, offset, int(price > closes[asof])))
    return rows


def _arrays(rows: list[Observation]) -> tuple[Vector, Vector, Vector, Vector]:
    counts = Counter(r.origin for r in rows)
    if not counts:
        raise ValueError("empty sample: check data coverage around the 2025 split")
    mass = np.array([1.0 / counts[r.origin] for r in rows]) / len(counts)
    return (
        np.array([r.factors for r in rows]),
        np.array([r.offset for r in rows]),
        np.array([r.up for r in rows], dtype=float),
        mass,
    )


@dataclass(frozen=True)
class Fit:
    mean: Vector
    scale: Vector
    weights: Vector

    def parameters(self) -> dict[str, list[float]]:
        return dict(mean=self.mean.tolist(), scale=self.scale.tolist(), weights=self.weights.tolist())


def _fit(rows: list[Observation]) -> Fit:
    x, offset, y, mass = _arrays(rows)
    mean = mass @ x
    scale = np.sqrt(mass @ ((x - mean) ** 2))
    scale[scale < 1e-12] = 1.0
    z = np.clip((x - mean) / scale, -3.0, 3.0)

    def objective(w: Vector) -> tuple[float, Vector]:
        logits = offset + z @ w
        loss = mass @ (np.logaddexp(0.0, logits) - y * logits)
        gradient = z.T @ (mass * (expit(logits) - y))
        return float(loss + 0.5 * L2 * (w @ w)), gradient + L2 * w

    result = minimize(objective, np.zeros(len(NAMES)), jac=True, method="BFGS", tol=1e-8)
    if not result.success or not np.all(np.isfinite(result.x)):
        raise RuntimeError(f"BTC direction fit failed: {result.message}")
    return Fit(mean, scale, result.x)


def _coverage(rows: list[Observation]) -> dict[str, object]:
    return {
        "rows": len(rows),
        "origins": len({r.origin for r in rows}),
        "first_origin": min(r.origin for r in rows).isoformat(),
        "last_origin": max(r.origin for r in rows).isoformat(),
        "last_expiry": max(r.expiry for r in rows).isoformat(),
        "by_days": dict(Counter(r.days for r in rows)),
    }


def _score(rows: list[Observation], fit: Fit) -> dict[str, object]:
    x, offset, y, mass = _arrays(rows)
    z = np.clip((x - fit.mean) / fit.scale, -3.0, 3.0)
    delta = np.clip(z @ fit.weights, -0.24, 0.24)

    def metrics(logits: Vector) -> dict[str, float]:
        p = expit(logits)
        return {
            "log_loss": float(mass @ (np.logaddexp(0.0, logits) - y * logits)),
            "brier": float(mass @ ((p - y) ** 2)),
            "accuracy": float(mass @ ((p > 0.5) == y)),
        }

    return {
        **_coverage(rows),
        "up_rate": float(mass @ y),
        "base": metrics(offset),
        "adjusted": metrics(offset + delta),
    }


def _save(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hourly", type=Path, required=True)
    parser.add_argument("--delivery", type=Path, required=True)
    args = parser.parse_args()
    closes = _hourly(args.hourly)
    prices = _deliveries(args.delivery)
    rows = _samples(closes, prices)
    train = [r for r in rows if r.expiry < SPLIT]
    holdout = [r for r in rows if r.origin >= SPLIT]
    frozen = _fit(train)
    validation = {
        "split": "train expiry < 2025-01-01; test origin >= 2025-01-01; no test refit",
        "purged": len(rows) - len(train) - len(holdout),
        "input": {"hourly_bars": len(closes), "delivery_days": len(prices)},
        "train": {**_coverage(train), **frozen.parameters()},
        "holdout": _score(holdout, frozen),
        "holdout_by_days": {
            str(h): _score([r for r in holdout if r.days == h], frozen) for h in HORIZONS
        },
    }
    refit = _fit(rows)
    last = max(r.expiry for r in rows)
    metadata: dict[str, object] = {
        "symbol": "BTC",
        "model": "extended_global",
        "source": "btc_delivery_fit",
        "names": list(NAMES),
        "clock": "08:00 UTC; 169 consecutive hourly closes strictly before origin",
        "horizons_days": list(HORIZONS),
        "short_days": [1, 7],
        "apply_days": [30],
        "selection": "30d enabled after historical validation; not an independent test of this gate.",
        "target": "BTC delivery at 08:00 UTC on day t+h > last hourly spot close before t",
        "baseline": "Phi(-0.5 * rv_7d * sqrt(h/365)); spot as forward; not option-book probabilities",
        "estimator": "offset logit without intercept; per-origin total mass equal; weighted standardization",
        "l2": L2,
        "z_clip": 3.0,
        "delta_clip": 0.24,
        "limitations": "Overlapping labels are dependent. Transfer to option-chain forwards and offsets is untested.",
    }
    params = {
        **metadata,
        "known": int(last.strftime("%Y%m%d")),
        "known_at": datetime.combine(last, ISSUE).isoformat(),
        **refit.parameters(),
        "fit": _coverage(rows),
    }
    _save(ROOT / "validation/btc_validation.json", {**metadata, **validation})
    _save(ROOT / "model/parameters/BTC.json", params)
    print(json.dumps(validation["holdout"], indent=2))


if __name__ == "__main__":
    main()
