"""Load the three fitted slope components for each supported commodity."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import numpy as np

from .daily import NAMES

MODEL = "hierarchical_multitask"
SOURCE = "commodity_hierarchical_tick"
DIRECTORY = Path(__file__).resolve().parent / "parameters"
SECTORS = {
    "贵金属": "AG AU",
    "有色金属": "AL AO CU NI PB SN ZN",
    "新能源": "LC SI",
    "黑色金属": "I RB SF SM",
    "能源": "PG SC ZC",
    "基础化工": "FG SA SH UR V",
    "石化聚酯": "EB EG L MA PF PP PX TA",
    "橡胶": "BR RU",
    "油脂油料": "A B M OI P PK RM Y",
    "农牧软商品": "AP C CF JD SR",
}
SECTOR = {symbol: name for name, group in SECTORS.items() for symbol in group.split()}
LAYERS = ("market", "sector", "product")
Z_CLIP = 3.0
DELTA_CLIP = 0.24


def available_symbols() -> tuple[str, ...]:
    return tuple(sorted(SECTOR))


def validate_profile(symbol: str, profile: dict[str, Any]) -> None:
    fit = profile["fit"]
    if (fit.get("short_policy") != "q" or fit.get("training_terms") != "all"
            or profile["model"] != MODEL or profile["symbol"] != symbol or profile["source"] != SOURCE
            or profile["sector"] != SECTOR[symbol] or tuple(profile["names"]) != NAMES
            or profile["z_clip"] != Z_CLIP or profile["delta_clip"] != DELTA_CLIP
            or profile["lag"] != 1 or profile["known"] != fit["through"]
            or not 0 < fit["settlement_dates"] <= fit["rows"] <= fit["market_rows"]
            or not fit["last_expiry"] <= fit["last_ready"] <= fit["through"]):
        raise ValueError(f"inconsistent parameter profile: {symbol}")
    parts = profile["components"]
    if set(parts) != set(LAYERS):
        raise ValueError(f"invalid hierarchical components: {symbol}")
    matrix = np.asarray([profile["mean"], profile["scale"], profile["weights"],
                         *(parts[k] for k in LAYERS)], dtype=float)
    if (matrix.shape != (6, len(NAMES)) or not np.isfinite(matrix).all()
            or (matrix[1] <= 0).any()
            or not np.allclose(matrix[2], matrix[3:].sum(axis=0), rtol=0., atol=1e-12)):
        raise ValueError(f"invalid hierarchical coefficients: {symbol}")


@lru_cache(maxsize=len(SECTOR))
def _profile(symbol: str) -> dict[str, Any]:
    if symbol not in SECTOR:
        raise ValueError("unsupported commodity")
    profile = json.loads((DIRECTORY / f"{symbol}.json").read_text(encoding="utf-8"))
    validate_profile(symbol, profile)
    return profile


def get_parameters(symbol: str) -> dict[str, Any]:
    """Load by symbol without exposing mutable cached state or accepting paths."""
    if not isinstance(symbol, str) or not symbol.isascii() or not symbol.isalpha():
        raise ValueError("expected a commodity code")
    return deepcopy(_profile(symbol.upper()))


def factor_adjustment(symbol: str, features: dict[str, float | None], sessions: int, term: str) -> dict[str, Any]:
    """Evaluate the frozen hierarchy. predict_distribution also checks the vintage."""
    profile = get_parameters(symbol)
    if type(sessions) is not int or sessions < 1 or term not in ("short", "main", "medium", "long"):
        raise ValueError("invalid sessions or term")
    if isinstance(features, dict) and "carry_roll_yield" not in features:
        features = dict(features, carry_roll_yield=None)
    if not isinstance(features, dict) or set(features) != set(NAMES[:-2]):
        raise ValueError("feature keys must match the input factors exactly")
    for key, v in features.items():
        if v is not None and (type(v) not in (float, int) or not np.isfinite(v)):
            raise ValueError(f"invalid factor: {key}")
    raw = np.array([*(features[k] for k in NAMES[:-2]), np.log(sessions), float(term == "short")], float)
    z = np.nan_to_num((raw-profile["mean"])/profile["scale"]).clip(-Z_CLIP, Z_CLIP)
    weights = np.asarray(profile["weights"])
    layers = {key: float(z @ profile["components"][key]) for key in LAYERS}
    delta = float(np.clip(sum(layers.values()), -DELTA_CLIP, DELTA_CLIP))
    active = bool(np.any(np.isfinite(raw[:-2]) & (weights[:-2] != 0)))
    status = "short_gated" if term == "short" else "active" if active else "missing_factors"
    return dict(status=status, raw_delta_logit=delta,
                delta_logit=delta if status == "active" else 0.0, layer_logits=layers,
                contributions=dict(zip(NAMES, (z*weights).tolist(), strict=True)))
