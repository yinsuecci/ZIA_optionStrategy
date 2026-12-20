"""Refit the commodity hierarchy at each vintage and score it against the same book's Q."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.engine import _tilt_cdf
from tools.fit_ticks import KEY, Panel, crps, load_panel
from tools.hierarchy import PARENT, ROOTS, SECTOR

WORK = ROOT / ".private/hierarchy"
TEST_FROM = 20250101
METRICS = ("crps", "brier")
SCORES = [f"{method}_{metric}" for method in ("q", "hierarchical") for metric in METRICS]


def run(panel: Panel) -> pd.DataFrame:
    rows = []
    fields = [*KEY, "band", "sessions", "feature_day", "ready", "clock", "F", "settle", "n_legs", "q_up"]
    for n, idx in panel.vintages(TEST_FROM):
        sub = panel.data.iloc[idx]
        if n < 1 or panel.ready[n - 1] >= sub.day.min() or not sub.feature_day.lt(sub.day).all():
            raise ValueError("training labels and factors must predate each forecast")
        train = panel.training(n)
        model = train.fit()
        z, ids = train.transform(panel.x[idx]), panel.ids[idx]
        row = sub[fields].rename(columns={"F": "forward", "settle": "settlement"})
        row["market_n"] = n
        row["market_last_ready"] = panel.ready[n - 1]
        row["train_expiries"] = row.symbol.map(panel.data.iloc[:n].groupby("symbol").end.nunique())
        row["market_logit"] = z @ model.market
        row["sector_logit"] = (z * model.sector[PARENT[ids]]).sum(axis=1)
        row["product_logit"] = (z * model.product[ids]).sum(axis=1)
        row["delta_logit"] = model.delta(z, ids)
        row["actual_up"] = panel.y[idx].astype(int)
        row["hierarchical_up"] = expit(panel.offset[idx] + row.delta_logit.to_numpy())
        row["q_brier"] = (row.q_up - row.actual_up)**2
        row["hierarchical_brier"] = (row.hierarchical_up - row.actual_up)**2
        losses = []
        for book, target in zip(sub.itertuples(index=False), row.hierarchical_up, strict=True):
            x, q, f, y = book.price, book.cdf, book.F, book.settle
            if abs(1.0 - np.interp(f, x, q) - book.q_up) > 1e-10:
                raise ValueError("probability does not match book distribution")
            tilted, _ = _tilt_cdf(x, q, f, target)
            losses.append((crps(x, q, y) / f, crps(x, tilted, y) / f))
        row[["q_crps", "hierarchical_crps"]] = np.asarray(losses)
        rows.append(row)
    if not rows:
        raise ValueError("no eligible out-of-sample books")
    df = pd.concat(rows).sort_values(KEY).reset_index(drop=True)
    if df.duplicated(KEY).any() or not np.isfinite(df[SCORES]).all().all():
        raise ValueError("duplicate forecasts or nonfinite scores")
    df["sector"] = df.symbol.map(SECTOR)
    return df


def summary(df: pd.DataFrame) -> pd.DataFrame:
    groups = df.groupby("symbol")
    table = groups.agg(test_n=("end", "size"), test_expiries=("end", "nunique"),
                       start=("day", "min"), last=("day", "max"), train_min=("train_expiries", "min"))
    table = table.join(groups[SCORES].mean()).reindex(ROOTS).reset_index()
    counts = ["test_n", "test_expiries"]
    table[counts] = table[counts].fillna(0).astype(int)
    table.insert(1, "sector", table.symbol.map(SECTOR))
    for metric in METRICS:
        table[metric + "_vs_q"] = table["hierarchical_" + metric] - table["q_" + metric]
    return table


def comparisons(df: pd.DataFrame) -> pd.DataFrame:
    dates = df.end.nunique()
    if dates < 2:
        raise ValueError("at least two distinct expiries are needed for clustered intervals")
    # Hold product weights fixed and perturb all forecasts for the same expiry together.
    w = 1.0 / (df.symbol.nunique() * df.groupby("symbol").symbol.transform("size"))
    signs = np.random.default_rng(4117).choice([-1., 1.], size=(40000, dates))
    rows = []
    for metric in METRICS:
        q, h = df["q_" + metric], df["hierarchical_" + metric]
        diff = h - q
        avg = w @ diff
        by_date = (w * (diff - avg)).groupby(df.end).sum().to_numpy()
        perturb = signs @ by_date * np.sqrt(dates / (dates - 1))
        lo, hi = avg + np.quantile(perturb, [.025, .975])
        rows.append(dict(reference="q", metric=metric, reference_score=w @ q, hierarchical_score=w @ h,
                         delta=avg, percent=100 * avg / (w @ q) if w @ q else np.nan,
                         low95=lo, high95=hi, improved=int((diff.groupby(df.symbol).mean() < 0).sum()),
                         n=len(df), symbols=df.symbol.nunique(), dates=dates))
    return pd.DataFrame(rows)


def subgroups(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive only; these scores are never used for training."""
    enough = df.groupby("symbol").end.transform("nunique") >= 10
    vendor = df.clock.eq("vendor_assumed_lag")
    groups = {"all": df, "10plus_expiries": df[enough], "under10_expiries": df[~enough],
              "official": df[~vendor], "vendor": df[vendor]}
    groups.update({f"term_{k}": g for k, g in df.groupby("band")})
    return pd.DataFrame([
        dict(scope=k, symbols=g.symbol.nunique(), test_n=len(g), dates=g.end.nunique(),
             **g.groupby("symbol")[SCORES].mean().mean().to_dict()) for k, g in groups.items()
    ])


def main() -> None:
    pairs = run(load_panel())
    comparison = comparisons(pairs)
    WORK.mkdir(exist_ok=True, parents=True)
    tables = {"pairs": pairs, "summary": summary(pairs), "comparisons": comparison,
              "subgroups": subgroups(pairs)}
    for name, table in tables.items():
        table.to_csv(WORK / f"hierarchical_{name}.csv", index=False, encoding="utf-8-sig")
    print(comparison.to_string(index=False))
    print("Forecast dates:", pairs.day.nunique(), "training vintages:", pairs.market_last_ready.nunique())


if __name__ == "__main__":
    main()
