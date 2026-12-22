"""Paired Round 4 research replay: python -B -m tools.round4.

Beta PIT calibration (Fackler & King; Gneiting & Ranjan) is applied at
grid knots, retaining the archive's uniform density within each bin.
Power utility follows Bliss & Panigirtzoglou. Penalties, localization
and the two R3 compositions are fixed, not selected on the test window.
"""
from __future__ import annotations

import os
from itertools import product
from typing import Any, NamedTuple

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import betainc, betaincc, betaln, digamma, expit, logit
from scipy.stats import t

from model.engine import _tilt_cdf
from tools.fit_ticks import BASE_FACTORS, BOOKS, KEY, Panel, crps
from tools.hierarchy_replay import METRICS, TEST_FROM, WORK, scores
from tools.round3 import CS

REFS = ("q", "R3")
METHODS = (*REFS, "beta_cal_only", "crra_only", "r3_beta_cal",
           "r3_beta_direct", "r3_loc_tilt", "r3_beta_loc")
BETA_L2, GAMMA_L2, KAPPA = 50., 20., .15


def save(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(WORK / f"round4_{name}.csv", index=False, encoding="utf-8-sig")


def archived_panel() -> Panel:
    books = pd.read_parquet(BOOKS)
    base = pd.read_parquet(BOOKS.with_name("inputs.parquet"))
    features = pd.read_csv(WORK / "round3_features.csv", float_precision="round_trip")
    data = books.merge(base[[*KEY, "feature_day", *BASE_FACTORS]], on=KEY, validate="1:1")
    data = data[(data.ready > 0) & (data.feature_day > 0)]
    keys = [*KEY, "feature_day", "ready", "F", "settle", "q_up"]
    joined = data.merge(features[keys + CS], on=keys, validate="1:1")
    if not len(joined) == len(data) == len(features) == 4141:
        raise ValueError("incomplete Round 3 training archive")
    return Panel(joined)


def bin_index(x: np.ndarray, y: float) -> int:
    return len(x)-2 if y == x[-1] else int(x.searchsorted(y, side="right"))-1


def fit_beta(pit: np.ndarray) -> tuple[float, float]:
    # Only training PIT endpoints require a finite log likelihood.
    u = np.clip(pit, 1e-12, 1-1e-12)
    logs = np.array([np.log(u).sum(), np.log1p(-u).sum()])

    def objective(z: np.ndarray) -> tuple[float, np.ndarray]:
        shape = np.exp(z)
        loss = len(u)*betaln(*shape) - (shape-1) @ logs + BETA_L2*(z @ z)/2
        grad = len(u)*(digamma(shape)-digamma(shape.sum())) - logs
        return float(loss), shape*grad + BETA_L2*z

    result = minimize(objective, np.zeros(2), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-14, "maxls": 60})
    if not result.success or np.linalg.norm(result.jac, np.inf) > 1e-3:
        raise ArithmeticError(result.message)
    a, b = np.exp(result.x)
    return float(a), float(b)


def fit_gamma(p: np.ndarray, u: np.ndarray, realized: np.ndarray) -> float:
    """Derivative of log normalizers minus realized log weights, plus ridge."""
    def derivative(gamma: float) -> float:
        w = p * np.exp(gamma*u)
        means = np.einsum("ij,ij->i", w, u) / w.sum(axis=1)
        return float((means-realized).sum() + GAMMA_L2*gamma)

    if derivative(-3.) >= 0:
        return -3.
    if derivative(3.) <= 0:
        return 3.
    return float(brentq(derivative, -3., 3., xtol=1e-10))


class Calibration:
    """Cache sufficient inputs incrementally, only after label release."""

    def __init__(self, size: int) -> None:
        self.pit = np.empty(size)
        self.p = np.empty((size, 1200))
        self.u = np.empty_like(self.p)
        self.realized = np.empty(size)
        self.seen = self.supported = 0

    def fit(self, released: pd.DataFrame) -> dict[str, float]:
        for b in released.iloc[self.seen:].itertuples():
            self.pit[self.seen] = np.interp(b.settle, b.price, b.cdf)
            self.seen += 1
            j = bin_index(b.price, b.settle)
            p = np.diff(b.cdf)
            # A power tilt cannot give an out-of-grid outcome positive density.
            if not 0 <= j < len(p) or p[j] == 0:
                continue
            i = self.supported
            self.p[i] = p
            self.u[i] = np.log((b.price[1:]+b.price[:-1])/(2*b.F))
            self.realized[i] = self.u[i, j]
            self.supported += 1
        pit = self.pit[:self.seen]
        a, b = fit_beta(pit)
        k = self.supported
        gamma = fit_gamma(self.p[:k], self.u[:k], self.realized[:k])
        return dict(alpha=a, beta=b, gamma=gamma, beta_l2=BETA_L2, gamma_l2=GAMMA_L2,
                    kappa=KAPPA, beta_endpoints=int(((pit == 0) | (pit == 1)).sum()),
                    crra_excluded=self.seen-k)


class Law(NamedTuple):
    cdf: np.ndarray
    mass: np.ndarray


def reweight(p: np.ndarray, log_weight: np.ndarray) -> Law:
    w = p * np.exp(log_weight)
    w /= w.sum()
    # Sum from the nearer end. Keep masses separately: adjacent CDF values
    # near one can round to the same float even with positive density.
    c = np.r_[0., w.cumsum()]
    right = np.r_[1.-w[::-1].cumsum()[::-1], 1.]
    return Law(np.where(c < .5, c, right), w)


def beta_law(c: np.ndarray, a: float, b: float) -> Law:
    left = betainc(a, b, c)
    right = betaincc(a, b, c)
    mass = np.where(c[:-1] < .5, np.diff(left), -np.diff(right))
    return Law(np.where(c < .5, left, 1.-right), mass)


def statistic(u: np.ndarray, p: np.ndarray) -> np.ndarray:
    return u / np.sqrt(p @ ((u-p @ u)**2))


def shifted(base: Law, x: np.ndarray, f: float, delta: float,
            stat: np.ndarray) -> Law:
    if not delta:
        return base
    target = expit(logit(1.-np.interp(f, x, base.cdf))+delta)
    centered = np.clip((x[1:]-f)/np.diff(x), 0., 1.) - target

    def residual(eta: float) -> float:
        return float((base.mass*np.exp(eta*stat)) @ centered)

    eta = brentq(residual, -8., 8., xtol=1e-14)
    law = reweight(base.mass, eta*stat)
    if abs(law.mass @ centered) >= 1e-12:
        raise ArithmeticError("digital target missed")
    return law


def forecasts(book: Any, delta: float, params: dict[str, float]) -> dict[str, Law]:
    x, f, c = book.price, book.F, book.cdf
    q = Law(c, np.diff(c))
    beta = beta_law(c, params["alpha"], params["beta"])
    u = np.log((x[1:]+x[:-1])/(2*f))
    z, zb = statistic(u, q.mass), statistic(u, beta.mass)
    g, gb = np.tanh(z), np.tanh(zb)
    r3, eta = q, 0.
    if delta:
        target = expit(logit(1.-np.interp(f, x, c))+delta)
        post, info = _tilt_cdf(x, c, f, target)
        eta = info["eta"]
        r3 = Law(post, reweight(q.mass, eta*g).mass)
    return {
        "q": q, "R3": r3, "beta_cal_only": beta,
        "crra_only": reweight(q.mass, params["gamma"]*u),
        "r3_beta_cal": shifted(beta, x, f, delta, gb),
        # Transfer the original R3 likelihood ratio, without re-solving eta.
        "r3_beta_direct": reweight(beta.mass, eta*g) if delta else beta,
        "r3_loc_tilt": shifted(q, x, f, delta, g*np.exp(-KAPPA*z*z)),
        "r3_beta_loc": shifted(beta, x, f, delta, gb*np.exp(-KAPPA*zb*zb)),
    }


def evaluate(book: Any, law: Law) -> dict[str, float]:
    x, y, f = book.price, book.settle, book.F
    c, p = law
    j = bin_index(x, y)
    if (c[0] != 0 or c[-1] != 1 or not (np.diff(c) >= 0).all()
            or not (p >= 0).all() or abs(p.sum()-1) > 1e-12
            or not np.array_equal(p > 0, np.diff(book.cdf) > 0)
            or np.max(abs(p.cumsum()-c[1:])) > 1e-12
            or not 0 <= j < len(p) or not p[j] > 0):
        raise ArithmeticError(f"invalid law or settlement support: {book.future} {book.day}")
    up = 1.-np.interp(f, x, c)
    out = dict(crps=crps(x, c, y)/f, nll=np.log((x[j+1]-x[j])/f)-np.log(p[j]),
               brier=(up-int(y > f))**2, pit=np.interp(y, x, c), up=up,
               min_mass=p[p > 0].min(), mass_error=abs(p.sum()-1))
    if not np.isfinite(list(out.values())).all():
        raise ArithmeticError("nonfinite score")
    return out


def half_kelly(w: np.ndarray, payoff: np.ndarray, cap: float) -> float:
    if w @ payoff <= 1e-12:
        return 0.

    def slope(b: float) -> float:
        return float(w @ (payoff/(1.+b*payoff)))

    return .5*(cap if slope(cap) >= 0 else brentq(slope, 0., cap))


def positions(book: Any, p: np.ndarray) -> tuple[float, float]:
    """Signed futures and option notionals. Negative option means long put."""
    x, k, f, disc = book.price, book.strike, book.F, book.discount
    split = np.unique(np.r_[x, k]) if x[0] < k < x[-1] else x
    width = np.diff(split)
    mid = (split[1:]+split[:-1])/2
    j = x.searchsorted(mid)-1
    h = width/np.sqrt(12.)
    s = np.r_[mid-h, mid+h]
    w = np.tile(.5*p[j]*width/np.diff(x)[j], 2)
    payoff = disc*(s/f-1.)
    side = np.sign(w @ payoff)
    worst = max(0., -side*disc*(x[0]/f-1.), -side*disc*(x[-1]/f-1.))
    future = side*half_kelly(w, side*payoff, .9/max(.9, worst))
    utility, option = 0., 0.
    for sign, ask in [(1, book.ca), (-1, book.pa)]:
        payoff = (disc*np.maximum(sign*(s-k), 0.)-ask)/f
        size = half_kelly(w, payoff, min(1., .1*f/ask))
        value = w @ np.log1p(size*payoff)
        if value > utility:
            utility, option = value, sign*size
    return float(future), float(option)


def settlement(book: Any, future: float, option: float) -> float:
    xf = book.discount*(book.settle/book.F-1.)
    intrinsic = max(0., np.sign(option)*(book.settle-book.strike))
    xo = (book.discount*intrinsic-(book.ca if option > 0 else book.pa))/book.F
    return float((future*xf+abs(option)*xo-.001*(abs(future)+abs(option)))/2)


def verify_archive(df: pd.DataFrame) -> None:
    old = pd.read_csv(WORK / "round3_pairs.csv", float_precision="round_trip")
    old = old.sort_values(KEY).reset_index(drop=True)
    if (len(df), df.symbol.nunique(), df.end.nunique(), df.market_n.nunique()) != (1101, 45, 78, 63):
        raise ValueError("unexpected OOS panel")
    for col in [*KEY, "ready", "feature_day", "market_n", "market_last_ready", "F", "settle"]:
        np.testing.assert_array_equal(df[col], old[col], err_msg=col)
    for method, archive in zip(REFS, ["q", "gated_plus_cs_carry"], strict=True):
        for metric in METRICS:
            col = f"{method}_{metric}"
            if col == "R3_nll":
                # The archive differences rounded CDF knots; the replay retains
                # the pre-rounding Esscher masses even in the extreme right tail.
                np.testing.assert_allclose(df[col], df.R3_archive_nll, atol=1e-7, rtol=0.)
                col = "R3_archive_nll"
            np.testing.assert_allclose(df[col], old[f"{archive}_{metric}"], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(df.R3_delta, old.gated_plus_cs_carry_delta, atol=1e-12, rtol=0.)


def replay() -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = archived_panel()
    cache = Calibration(len(panel.data))
    vintages, rows = [], []
    for n, idx in panel.vintages(TEST_FROM):
        sub = panel.data.iloc[idx]
        if not (n > cache.seen and panel.ready[n-1] < sub.day.min()
                and (panel.ready.searchsorted(sub.day, side="left") == n).all()):
            raise ValueError("invalid release cutoff")
        params = cache.fit(panel.data.iloc[:n])
        train = panel.training(n)
        raw = train.fit().delta(train.transform(panel.x[idx]), panel.ids[idx])
        fields = dict(market_n=n, market_last_ready=panel.ready[n-1])
        vintages.append(dict(**fields, first_day=sub.day.min(), last_day=sub.day.max(),
                             books=len(idx), **params))
        for book, delta in zip(sub.itertuples(), np.where(sub.is_short, 0., raw), strict=True):
            row = {k: getattr(book, k) for k in [*KEY, "F", "settle", "feature_day", "ready", "band"]}
            row.update(fields, R3_delta=delta)
            laws = forecasts(book, delta, params)
            for name, law in laws.items():
                fut, opt = positions(book, law.mass)
                result = evaluate(book, law)
                # Same digital constraint by construction. Avoid testing
                # floating-point noise as a paired Brier difference.
                if name in ("r3_loc_tilt", "r3_beta_loc"):
                    ref = "R3" if name == "r3_loc_tilt" else "r3_beta_cal"
                    if abs(result["up"]-row[ref+"_up"]) >= 1e-12:
                        raise ArithmeticError("localized digital mismatch")
                    result["up"] = row[ref+"_up"]
                    result["brier"] = row[ref+"_brier"]
                result.update(futures=fut, option=opt, pnl=settlement(book, fut, opt))
                row.update({f"{name}_{k}": v for k, v in result.items()})
            row["R3_archive_nll"] = scores(book.price, laws["R3"].cdf, book.F, book.settle)[1]
            rows.append(row)
    df = pd.DataFrame(rows).sort_values(KEY).reset_index(drop=True)
    verify_archive(df)
    return df, pd.DataFrame(vintages)


def paired(diff: np.ndarray, weights: np.ndarray, end: np.ndarray) -> dict[str, float]:
    delta = float(weights @ diff)
    groups = np.unique(end, return_inverse=True)[1]
    cluster = np.bincount(groups, weights=weights*(diff-delta))
    g = len(cluster)
    se = np.sqrt((cluster @ cluster)*g/(g-1))
    stat = delta/se if se else (0. if delta == 0 else np.sign(delta)*np.inf)
    radius = t.ppf(.975, g-1)*se
    return dict(delta=delta, se=se, t=stat, p=2*t.sf(abs(stat), g-1),
                low95=delta-radius, high95=delta+radius)


def holm(p: pd.Series) -> pd.Series:
    ordered = p.sort_values()
    return (ordered*np.arange(len(p), 0, -1)).cummax().clip(upper=1.).reindex(p.index)


def compare(df: pd.DataFrame, scope: str, tail: bool = False) -> pd.DataFrame:
    end = df.end.to_numpy()
    w = (np.full(len(df), 1./len(df)) if tail else
         1./(df.symbol.nunique()*df.groupby("symbol").symbol.transform("size").to_numpy()))
    rows = []
    for ref, name, metric in product(REFS, METHODS, ("nll",) if tail else METRICS):
        score = df[f"{name}_{metric}"].to_numpy()
        diff = score-df[f"{ref}_{metric}"].to_numpy()
        rows.append(dict(scope=scope, method=name, reference=ref, metric=metric,
                         books=len(df), symbols=df.symbol.nunique(), expiries=df.end.nunique(),
                         score=w @ score, **paired(diff, w, end)))
    result = pd.DataFrame(rows)
    other = result[result.method != result.reference]
    # Exclude self-comparisons. Seven contrasts per metric or 21 jointly per reference.
    result["p_holm"] = other.groupby(["reference", "metric"]).p.transform(holm)
    result["p_holm_joint"] = other.groupby("reference").p.transform(holm)
    return result


def calibration(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    end = df.end.to_numpy()
    dates, codes = np.unique(end, return_inverse=True)
    g = len(dates)
    draws = np.random.default_rng(20260525).standard_normal((20000, g))
    rows = []
    for name in METHODS:
        u = df[f"{name}_pit"].to_numpy()
        order = np.argsort(u)
        values, counts = np.unique(u, return_counts=True)
        last = counts.cumsum()
        h = last/n
        ks = max((h-values).max(), (values-(last-counts)/n).max())
        # Evaluate the multiplier process at distinct PIT jumps, including ties.
        events = np.eye(g)[codes[order]].cumsum(axis=0)[last-1]
        centered = (events-h[:, None]*events[-1])*np.sqrt(g/(g-1))/n
        exceed = sum((np.abs(block @ centered.T).max(axis=1) >= ks).sum()
                     for block in np.split(draws, 20))
        row = dict(method=name, pit_mean=u.mean(), pit_variance=u.var(), ks_d=ks,
                   ks_cluster_p=(exceed+1)/(len(draws)+1))
        for level in (5, 10, 90, 95):
            hit = u <= level/100
            key = f"q{level:02}"
            row[key] = hit.mean()
            row[key+"_hits"] = hit.sum()
            row[key+"_p"] = paired(hit-level/100, np.full(n, 1/n), end)["p"]
        rows.append(row)
    return pd.DataFrame(rows)


def economics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    grouped = df.groupby("end", sort=True)
    path = pd.DataFrame(index=grouped.size().index)
    n = len(path)
    span = (pd.Timestamp(str(df.end.max()))-pd.Timestamp(str(df.day.min()))).days
    rows = []
    for name in METHODS:
        pnl = grouped[name+"_pnl"].sum().to_numpy()/256
        wealth = np.r_[1., 1.+pnl.cumsum()]
        returns = pnl/wealth[:-1]
        logs = np.log1p(returns)*1e4
        path[name+"_increment"] = pnl
        path[name+"_wealth"] = wealth[1:]
        path[name+"_log_bp"] = logs
        fut, opt = df[name+"_futures"], df[name+"_option"]
        row = dict(method=name, cost_bp=10, expiries=n, calendar_days=span,
                   active=((fut != 0) | (opt != 0)).sum(), longs=(fut > 0).sum(),
                   shorts=(fut < 0).sum(), calls=(opt > 0).sum(), puts=(opt < 0).sum(),
                   total_return=wealth[-1]-1., log_bp=logs.mean(),
                   sharpe=returns.mean()/returns.std(ddof=1)*np.sqrt(n*365.25/span),
                   settlement_mdd=(1.-wealth/np.maximum.accumulate(wealth)).max())
        rows.append(row)
    for row in rows:
        for ref in REFS:
            diff = path[row["method"]+"_log_bp"]-path[ref+"_log_bp"]
            test = paired(diff.to_numpy(), np.full(n, 1/n), path.index.to_numpy())
            row.update({k+"_vs_"+ref: v for k, v in test.items()})
    result = pd.DataFrame(rows)
    for ref in REFS:
        mask = result.method != ref
        result.loc[mask, "p_holm_vs_"+ref] = holm(result.loc[mask, "p_vs_"+ref])
    return result, path.reset_index()


def gates(overall: pd.DataFrame, calib: pd.DataFrame, tails: pd.DataFrame,
          econ: pd.DataFrame) -> pd.DataFrame:
    delta = overall[overall.reference == "R3"].pivot(index="method", columns="metric", values="delta")
    down = tails[(tails.reference == "R3") & (tails.scope == "downside10")].set_index("method")
    c, e = calib.set_index("method"), econ.set_index("method")
    table = delta.add_prefix("delta_").join(c[["pit_mean", "ks_d", "q05"]])
    table["downside_delta_nll"] = down.delta
    table = table.join(e[["sharpe", "settlement_mdd"]])
    table["proper_scores"] = (delta.crps < 0) & (delta.nll < 0) & (delta.brier <= 0)
    table["calibration_tail"] = ((abs(c.pit_mean-.5) < abs(c.loc["R3", "pit_mean"]-.5))
                                 & (c.ks_d < c.loc["R3", "ks_d"])
                                 & (abs(c.q05-.05) < abs(c.loc["R3", "q05"]-.05))
                                 & (down.delta < 0))
    table["economics"] = ((e.sharpe >= e.loc["R3", "sharpe"])
                          & (e.settlement_mdd <= e.loc["R3", "settlement_mdd"]))
    table["passes_empirical_gates"] = table[["proper_scores", "calibration_tail", "economics"]].all(axis=1)
    return table.loc[list(METHODS[2:])].reset_index()


def report(df: pd.DataFrame) -> None:
    overall = compare(df, "overall")
    periods = pd.concat([compare(group, label) for label, group in [
        ("2025 H1", df[df.day < 20250701]),
        ("2025 H2", df[df.day.between(20250701, 20251231)]),
        ("2026-01~02", df[df.day.between(20260101, 20260228)])]])
    r = df.settle/df.F-1.
    lo, hi = r.quantile(.1), r.abs().quantile(.9)
    tails = pd.concat([compare(df[r <= lo], "downside10", True).assign(threshold=lo),
                       compare(df[r.abs() >= hi], "extreme10", True).assign(threshold=hi)])
    # Ex-post attribution only: does localization protect bullish crash books
    # at the expense of correctly bearish tilts?
    downside = df[r <= lo]
    attribution = []
    for sign, group in downside.groupby(np.sign(downside.R3_delta)):
        for name in METHODS:
            diff = group[name+"_nll"]-group.R3_nll
            attribution.append(dict(direction={-1: "bearish", 0: "gated", 1: "bullish"}[sign],
                                    method=name, books=len(group), expiries=group.end.nunique(),
                                    delta_vs_R3=diff.mean(), contribution=diff.sum()/len(downside)))
    calib = calibration(df)
    econ, path = economics(df)
    gate = gates(overall, calib, tails, econ)
    if not tails.books.eq(111).all() or periods.books.unique().tolist() != [342, 664, 95]:
        raise ValueError("audit slice mismatch")
    baseline = tails[(tails.method == "R3") & (tails.reference == "q")]
    np.testing.assert_allclose(baseline.delta, [.012444, -.060125], atol=5.1e-7, rtol=0)
    np.testing.assert_allclose(calib.ks_cluster_p[:2], [.05250, .10089], atol=5.1e-6, rtol=0)
    np.testing.assert_allclose(econ.sharpe[:2], [-1.785, 2.236], atol=.00051, rtol=0)
    np.testing.assert_allclose(econ.settlement_mdd[:2], [.00005, .00144], atol=.0000051, rtol=0)
    np.testing.assert_array_equal(econ.active[:2], [47, 689])
    for name, frame in [("comparisons", overall), ("periods", periods), ("tails", tails),
                        ("calibration", calib), ("economics", econ), ("expiry_path", path),
                        ("downside_attribution", pd.DataFrame(attribution)), ("gates", gate)]:
        save(frame, name)
    print(gate.to_string(index=False))


def main() -> None:
    df, vintages = replay()
    report(df)
    save(df, "pairs")
    save(vintages, "vintages")


if __name__ == "__main__":
    main()
