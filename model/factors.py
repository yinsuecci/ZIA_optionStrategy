"""Validated, read-only access to per-instrument coefficients."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import numpy as np

from .daily import NAMES

MODEL = "extended_global"
DIRECTORY = Path(__file__).resolve().parent / "parameters"


def available_symbols() -> tuple[str, ...]:
    return tuple(sorted(p.stem for p in DIRECTORY.glob("*.json") if p.stem.isalpha() and p.stem.isupper()))


@lru_cache(maxsize=64)
def _profile(symbol: str) -> dict[str, Any]:
    if symbol not in available_symbols():
        raise ValueError("unsupported symbol")
    profile = json.loads((DIRECTORY / f"{symbol}.json").read_text(encoding="utf-8"))
    names = profile["names"]
    n = 5 if symbol == "BTC" else 27
    source = "btc_delivery_fit" if symbol == "BTC" else "commodity_independent_tick"
    if (profile["model"] != MODEL or profile["symbol"] != symbol or profile["source"] != source
            or len(names) != n or len(set(names)) != n or names[-2:] != ["log_h", "is_short"]
            or profile["z_clip"] != 3 or profile["delta_clip"] != .24):
        raise ValueError(f"inconsistent parameter profile: {symbol}")
    matrix = np.asarray([profile[k] for k in ("mean", "scale", "weights")], float)
    if matrix.shape != (3, n) or not np.isfinite(matrix).all() or np.any(matrix[1] <= 0):
        raise ValueError(f"invalid coefficients: {symbol}")
    if symbol != "BTC":
        fit = profile["fit"]
        if (tuple(names) != NAMES or np.any(matrix[2, 22:25] != 0)
                or profile["lag"] != 1 or profile["known"] != fit["through"]
                or not fit["dated_contracts"]
                or any(c[:-4] != symbol for c in fit["dated_contracts"])):
            raise ValueError(f"inconsistent training data: {symbol}")
    return profile


def get_parameters(symbol: str) -> dict[str, Any]:
    """Load by symbol without exposing mutable cached state or accepting paths."""
    if not isinstance(symbol, str) or not symbol.isascii() or not symbol.isalpha():
        raise ValueError("expected a commodity code or BTC")
    return deepcopy(_profile(symbol.upper()))


def factor_adjustment(symbol: str, features: dict[str, float | None], sessions: int, term: str) -> dict[str, Any]:
    """Evaluate the frozen factors alone; predict_distribution also validates the vintage."""
    profile = get_parameters(symbol)
    if type(sessions) is not int or sessions < 1 or term not in ("short", "main", "medium", "long"):
        raise ValueError("invalid sessions or term")
    names = profile["names"]
    if not isinstance(features, dict) or set(features) != set(names[:-2]):
        raise ValueError("feature keys must match the symbol's input factors exactly")
    btc = profile["symbol"] == "BTC"
    for key, v in features.items():
        if v is None and not btc:
            continue
        if type(v) not in (float, int) or not np.isfinite(v):
            raise ValueError(f"invalid factor: {key}")
    if btc:
        if sessions not in profile["horizons_days"] or term != ("short" if sessions in profile["short_days"] else "main"):
            raise ValueError("BTC: 1/7 days require short; 30 days require main")
        if features["rv_7d"] <= 0:
            raise ValueError("BTC rv_7d must be positive")
    raw = np.array([*(features[k] for k in names[:-2]), np.log(sessions), float(term == "short")], float)
    weights = np.asarray(profile["weights"])
    z = np.nan_to_num((raw-profile["mean"])/profile["scale"]).clip(-profile["z_clip"], profile["z_clip"])
    delta = float(np.clip(z @ weights, -profile["delta_clip"], profile["delta_clip"]))
    status = "active"
    if not np.any(np.isfinite(raw[:-2]) & (weights[:-2] != 0)):
        status = "missing_factors"
    elif btc and sessions not in profile["apply_days"]:
        status = "disabled_horizon"
    return dict(status=status, raw_delta_logit=delta, delta_logit=delta if status == "active" else 0.0,
                contributions=dict(zip(names, (z*weights).tolist(), strict=True)))
