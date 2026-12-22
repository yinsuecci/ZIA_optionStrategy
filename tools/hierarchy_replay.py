"""Refit the commodity hierarchy at each vintage and score it against the same book's Q."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.engine import _tilt_cdf
from tools.fit_ticks import BASE_FACTORS, KEY, Panel, crps, load_panel
from tools.hierarchy import PARENT, ROOTS, SECTOR, Training

WORK = ROOT / ".private/hierarchy"
TEST_FROM = 20250101
METRICS = ("crps", "nll", "brier")
METHODS = ('q', 'hierarchical_dir_all', 'hierarchical_dir_gated', 'vrp_logscale_only',
           'gated_dir_plus_vrp', 'gated_train_nonshort')
SCORES = [f"{method}_{metric}" for method in METHODS for metric in METRICS]


def scores(x: np.ndarray, c: np.ndarray, f: float, y: float) -> tuple[float, float, float]:
    p = np.diff(c)
    if (x.shape != (1201,) or c.shape != x.shape or not np.isfinite(x).all()
            or x[0] <= 0 or not (np.diff(x) > 0).all() or c[0] != 0 or c[-1] != 1
            or not (p >= 0).all() or abs(p.sum() - 1) > 1e-12):
        raise ValueError("invalid terminal law")
    # Right-hand density at knots; only the final bin includes its right endpoint.
    j = len(p)-1 if y == x[-1] else int(x.searchsorted(y, side="right"))-1
    if not 0 <= j < len(p) or p[j] == 0:
        raise ValueError("infinite NLL: settlement outside positive support")
    return (crps(x, c, y)/f, float(np.log((x[j+1]-x[j])/f)-np.log(p[j])),
            float((1-np.interp(f, x, c)-int(y > f))**2))


def design(panel: Panel) -> np.ndarray:
    d = panel.data
    if not d.feature_day.lt(d.day).all() or not d.is_short.eq(d.band.eq('short')).all():
        raise ValueError('invalid factor timing or term')
    iv = d.sd / np.sqrt(d.sessions)
    rv = d.rv_20.where(d.rv_20 > 0)
    return np.column_stack([np.log(iv/rv), d.log_h, d.is_short, np.log(d.rv_5.where(d.rv_5 > 0)/rv)])


def scale_fit(train: Training, data: pd.DataFrame, future: np.ndarray) -> np.ndarray:
    """Gaussian log-return NLL up to beta-independent constants, plus ridge."""
    z = np.column_stack([np.ones(len(data)), train.z])
    r2 = (np.log(data.settle.to_numpy()/data.F.to_numpy()) / data.sd.to_numpy())**2

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        raw = z @ beta
        eta = raw.clip(-.15, .15)
        scaled = r2 * np.exp(-2*eta)
        loss = np.sum(eta + .5*scaled) + 50*(beta @ beta)
        return float(loss), z.T @ ((1-scaled)*(np.abs(raw)<.15)) + 100*beta

    fit = minimize(objective, np.zeros(z.shape[1]), jac=True, method='L-BFGS-B', options={'maxls': 80})
    if not fit.success:
        raise ArithmeticError(fit.message)
    return np.exp((fit.x[0] + train.transform(future) @ fit.x[1:]).clip(-.15,.15))


def scale_grid(x: np.ndarray, c: np.ndarray, f: float, gamma: float) -> np.ndarray:
    scaled = f * (x/f)**gamma
    return scaled * (f / (np.diff(c) @ ((scaled[:-1]+scaled[1:])*.5)))


def tilt(x: np.ndarray, c: np.ndarray, f: float, delta: float) -> np.ndarray:
    if not delta:
        return c
    return _tilt_cdf(x, c, f, expit(logit(1-np.interp(f,x,c))+delta))[0]


def run(panel: Panel) -> pd.DataFrame:
    # Preserve the Round 2 benchmarks after promotion of the market ranks.
    panel = Panel(panel.data)
    panel.x = panel.data[BASE_FACTORS].to_numpy(dtype=float)
    rows = []
    features = design(panel)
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
        keep = np.flatnonzero(panel.data.is_short.to_numpy()[:n] == 0)
        restricted = Training(panel.x[keep], panel.ids[keep], panel.offset[keep], panel.y[keep])
        restricted_delta = restricted.fit().delta(restricted.transform(panel.x[idx]), ids)
        row['restricted_delta'] = np.where(sub.is_short, 0., restricted_delta)
        row['gated_delta'] = np.where(sub.is_short, 0., row.delta_logit)
        row['iv_today'] = sub.sd/np.sqrt(sub.sessions)
        row[['rv_5','rv_20']] = sub[['rv_5','rv_20']]
        row['vrp_gap'] = features[idx, 0]
        scale_train = Training(features[:n], train.ids, train.offset, train.y)
        row['gamma'] = scale_fit(scale_train, panel.data.iloc[:n], features[idx])
        losses = []
        for book, pred in zip(sub.itertuples(index=False), row.itertuples(index=False), strict=True):
            x, q, f, y = book.price, book.cdf, book.F, book.settle
            if abs(1.0 - np.interp(f, x, q) - book.q_up) > 1e-10:
                raise ValueError("probability does not match book distribution")
            sx = scale_grid(x, q, f, pred.gamma)
            for grid in (x, sx):
                if not abs(np.diff(q) @ ((grid[:-1]+grid[1:])*.5)/f - 1.) < 1e-12:
                    raise ValueError('nonmartingale base')
            all_dir = tilt(x,q,f,pred.delta_logit)
            gated = q if book.is_short else all_dir
            laws = [(x,q), (x,all_dir), (x,gated), (sx,q), (sx,tilt(sx,q,f,pred.gated_delta)),
                    (x,tilt(x,q,f,pred.restricted_delta))]
            losses.append([v for grid, law in laws for v in scores(grid, law, f, y)])
        row[SCORES] = np.asarray(losses)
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
    for method in METHODS[1:]:
        for metric in METRICS:
            key = method + "_" + metric
            table[key + "_vs_q"] = table[key] - table["q_" + metric]
    return table


def comparisons(df: pd.DataFrame) -> pd.DataFrame:
    dates = df.end.nunique()
    if dates < 2:
        raise ValueError("at least two distinct expiries are needed for clustered intervals")
    # Hold product weights fixed and perturb all forecasts for the same expiry together.
    w = 1.0 / (df.symbol.nunique() * df.groupby("symbol").symbol.transform("size"))
    signs = np.random.default_rng(4117).choice([-1., 1.], size=(40000, dates))
    rows = []
    for ref, method, metric in ((r, m, k) for i, r in enumerate(METHODS[:2])
                               for m in METHODS[i+1:] for k in METRICS):
        q, h = df[ref + "_" + metric], df[method + "_" + metric]
        diff = h - q
        avg = w @ diff
        by_date = (w * (diff - avg)).groupby(df.end).sum().to_numpy()
        perturb = signs @ by_date * np.sqrt(dates / (dates - 1))
        lo, hi = avg + np.quantile(perturb, [.025, .975])
        rows.append(dict(reference=ref, method=method, metric=metric, reference_score=w @ q, score=w @ h,
                         delta=avg, improvement_pct=-100 * avg / abs(w @ q) if w @ q else np.nan,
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
        table.to_csv(WORK / f"ablation_{name}.csv", index=False, encoding="utf-8-sig")
        prefix = 'hierarchical_dir_gated_'
        if name == 'comparisons':
            legacy = table[table.reference.eq('q') & table.method.eq(prefix[:-1])].copy()
            legacy = legacy.rename(columns={'score': 'hierarchical_score'})
            legacy['percent'] = -legacy.improvement_pct
        else:
            exclude = tuple(m + '_' for m in METHODS[1:] if m != prefix[:-1])
            legacy = table.loc[:, ~table.columns.str.startswith(exclude)].copy()
            legacy.rename(columns={col: col.replace(prefix, '' if col.endswith('_vs_q') else 'hierarchical_')
                                   for col in legacy if col.startswith(prefix)}, inplace=True)
            if name == 'pairs':
                legacy['delta_logit'] = legacy.pop('gated_delta')
                legacy['hierarchical_up'] = np.where(legacy.band.eq('short'), legacy.q_up, legacy.hierarchical_up)
                legacy.drop(columns=['restricted_delta', 'gamma', 'vrp_gap', 'iv_today', 'rv_5', 'rv_20'], inplace=True)
        legacy.to_csv(WORK / f'hierarchical_{name}.csv', index=False, encoding='utf-8-sig')
    print(comparison.to_string(index=False))
    print("Forecast dates:", pairs.day.nunique(), "training vintages:", pairs.market_last_ready.nunique())


if __name__ == "__main__":
    main()
