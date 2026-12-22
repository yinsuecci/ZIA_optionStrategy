"""Fit and export the commodity hierarchy from reconstructed 14:55 option books."""
from __future__ import annotations

from collections.abc import Iterator
from hashlib import sha256
import json
from pathlib import Path
import sys
from contextlib import ExitStack
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.daily import MARKET, NAMES
from model.factors import DELTA_CLIP, DIRECTORY, MODEL, SOURCE, Z_CLIP, validate_profile
from tools.hierarchy import MARKET_L2, PARENT, PRODUCT_L2, ROOTS, SECTOR, SECTOR_L2, Training
from tools.tick_inputs import KEY, build

BOOKS = ROOT / ".private/tick_fit/books.parquet"
BASE_FACTORS = [name for name in NAMES if name not in MARKET]
FACTORS = [*BASE_FACTORS,*MARKET]
MIN_ROLL = 5


class Panel:
    """Sort by label availability, not forecast date or scheduled expiry."""

    def __init__(self, data: pd.DataFrame) -> None:
        d = self.data = data.sort_values(["ready", *KEY]).reset_index(drop=True)
        if (d.duplicated(KEY).any() or not ((d.feature_day > 0) & (d.feature_day < d.day)
                & (d.day < d.end) & (d.end <= d.ready) & (d.q_up > 0) & (d.q_up < 1)
                & (d.settle > 0) & (d.F > 0) & (d.sessions > 0)).all()
                or not np.isfinite(d[["F", "settle", "ready"]]).all().all()):
            raise ValueError("invalid event, expiry, settlement or label vintage")
        self.x = d[FACTORS].to_numpy(dtype=float)
        self.ids = np.array([ROOTS.index(s) for s in d.symbol])
        self.offset = logit(d.q_up.to_numpy())
        self.y = (d.settle > d.F).to_numpy(dtype=float)
        self.ready = d.ready.to_numpy()

    def vintages(self, start: int) -> Iterator[tuple[int, np.ndarray]]:
        pending = np.flatnonzero(self.data.day.to_numpy() >= start)
        counts = np.searchsorted(self.ready, self.data.day.to_numpy()[pending], side="left")
        for n in np.unique(counts):
            idx = pending[counts == n]
            known = self.data.iloc[:n].groupby("symbol").end.nunique()
            idx = idx[self.data.symbol.iloc[idx].map(known).fillna(0).to_numpy() >= MIN_ROLL]
            if len(idx):
                yield int(n), idx

    def training(self, n: int) -> Training:
        if not 0 < n <= len(self.data):
            raise ValueError("invalid training cutoff")
        return Training(self.x[:n], self.ids[:n], self.offset[:n], self.y[:n])


def load_panel() -> Panel:
    books = pd.read_parquet(BOOKS)
    if (books.duplicated(KEY).any() or set(books.symbol) != set(ROOTS)
            or not books.max_age.between(0, 120).all() or not (books.day < books.end).all()):
        raise ValueError("check book coverage, uniqueness, quote ages or expiries")
    data = build(books)
    known = data.loc[(data.ready > 0) & (data.feature_day > 0)]
    if set(known.symbol) != set(ROOTS):
        raise ValueError("each commodity needs settled training books")
    return Panel(known)


def crps(x: np.ndarray, cdf: np.ndarray, y: float) -> float:
    """Exact CRPS for a piecewise linear CDF, including targets outside the grid."""
    width = np.diff(x)
    lo, hi = cdf[:-1], cdf[1:]
    full = width @ ((lo**2 + lo*hi + hi**2) / 3.)
    tail = np.clip(x[1:] - y, 0., width)
    return float(full + tail @ (1. - 2.*hi + (hi-lo)*tail/width) + max(0., x[0]-y, y-x[-1]))


def expand(values: np.ndarray, default: float = 0.) -> list[float]:
    # Map the replay design order back to the public input layout.
    by_name = dict(zip(FACTORS, values.tolist(), strict=True))
    return [by_name.get(name, default) for name in NAMES]


def profiles(panel: Panel) -> dict[str, dict[str, Any]]:
    data = panel.data
    train = panel.training(len(data))
    slopes = train.fit()
    combined = slopes.combined()
    through = int(panel.ready[-1])
    columns = [*KEY, "feature_day", "ready", "F", "q_up", "settle", *FACTORS]
    digest = sha256(data[columns].to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    scale = np.where(np.isfinite(train.scale), train.scale, 1.)
    result = {}
    for idx, symbol in enumerate(ROOTS):
        local = data.loc[data.symbol == symbol]
        profile = dict(
            symbol=symbol, model=MODEL, source=SOURCE, sector=SECTOR[symbol], known=through, lag=1,
            names=list(NAMES), mean=expand(train.mean), scale=expand(scale, 1.),
            weights=expand(combined[idx]), z_clip=Z_CLIP, delta_clip=DELTA_CLIP,
            components=dict(market=expand(slopes.market), sector=expand(slopes.sector[PARENT[idx]]),
                            product=expand(slopes.product[idx])),
            fit=dict(training_terms='all', short_policy='q', rows=len(local), settlement_dates=local.end.nunique(), last_expiry=int(local.end.max()),
                     last_ready=int(local.ready.max()), market_rows=len(data), through=through,
                     l2=dict(market=MARKET_L2, sector=SECTOR_L2, product=PRODUCT_L2),
                     input_digest=digest),
        )
        validate_profile(symbol, profile)
        result[symbol] = profile
    if len({tuple(p["weights"]) for p in result.values()}) != len(ROOTS):
        raise ValueError("expected distinct commodity slopes")
    return result


def main() -> None:
    panel = load_panel()
    fitted = profiles(panel)
    DIRECTORY.mkdir(exist_ok=True, parents=True)
    # Validate and serialize every profile before replacing any installed parameter.
    # Stage beside the targets so files inherit the deployment directory ACL on Windows.
    with ExitStack() as cleanup:
        staged: dict[str, Path] = {}
        for symbol, profile in fitted.items():
            with NamedTemporaryFile(dir=DIRECTORY, delete=False, mode='w', encoding='utf-8', newline='\n') as tmp:
                staged[symbol] = Path(tmp.name)
                cleanup.callback(staged[symbol].unlink, missing_ok=True)
                json.dump(profile, tmp, indent=2, ensure_ascii=False, allow_nan=False)
                tmp.write('\n')
        for symbol, path in staged.items():
            path.replace(DIRECTORY / f'{symbol}.json')
    print(f"{MODEL}: {len(fitted)} products, {len(panel.data)} settled books, through {panel.ready[-1]}")


if __name__ == "__main__":
    main()
