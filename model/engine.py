"""Soft-KL expiry distribution, frozen factor correction and smooth Esscher tilt."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit, logsumexp, ndtr, softmax

from .daily import MAX_GAP
from .factors import MODEL, factor_adjustment, get_parameters

SCHEMA_VERSION = "1.0.0"
PROJECT_NAME = "commodity-option-terminal-distribution"
_SHANGHAI_TZ = timezone(timedelta(hours=8))
VALID_TERMS = ("short", "main", "medium", "long")
Law = tuple[np.ndarray, np.ndarray]


def _timestamp(s: str) -> datetime:
    if not isinstance(s, str):
        raise ValueError("ISO-8601 timestamp string required")
    dt = datetime.fromisoformat(s.removesuffix("Z") + "+00:00" if s.endswith("Z") else s)
    if dt.tzinfo is None:
        raise ValueError("timezone-aware ISO-8601 timestamp required")
    return dt


def _positive(x: Any, name: str = "value") -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite positive number")
    n = float(x)
    if not np.isfinite(n) or n <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return n


def _checked_law(price: np.ndarray, cumulative: np.ndarray) -> Law:
    """Reject invalid external CDFs before deriving any prices or signals."""
    x, c = np.asarray(price, dtype=float), np.asarray(cumulative, dtype=float)
    if (
        x.ndim != 1 or x.size < 2 or c.shape != x.shape
        or not np.isfinite(x).all() or not np.isfinite(c).all()
        or x[0] <= 0 or np.any(np.diff(x) <= 0)
        or c[0] != 0 or c[-1] != 1 or np.any(np.diff(c) < 0)
    ):
        raise ValueError("expected increasing positive prices and a nondecreasing CDF from 0 to 1")
    return x, c


def solve_soft_kl(
    k: np.ndarray,
    call: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    sd: float,
) -> tuple[Law, dict[str, float]]:
    """Solve Soft-KL (lambda=1) risk-neutral distribution on forward-normalized strikes."""
    shift = np.where(call, np.maximum(1.0 - k, 0.0), np.maximum(k - 1.0, 0.0))
    scale = np.maximum(ask - bid, max(0.0002, 0.06 * sd))
    bw = sd / 4.0
    c = np.unique(np.r_[np.exp(sd * np.linspace(-5.0, 5.0, 65)), k[np.abs(np.log(k)) <= 5.0 * sd], 1.0])
    z = np.log(c)
    edges = np.r_[-np.inf, (z[1:] + z[:-1]) / 2.0, np.inf]
    logp = np.log(np.diff(ndtr((edges + sd**2 / 2.0) / sd)))
    d = (z - np.log(k[:, None])) / bw + bw / 2.0
    calls = c * ndtr(d) - k[:, None] * ndtr(d - bw)
    a = np.where(k[:, None] >= 1.0, calls, calls - c + k[:, None]) / scale[:, None]
    m = (c - 1.0) / sd
    mat = np.vstack([a, -a, m])
    rhs = np.r_[(ask - shift) / scale, (shift - bid) / scale, 0.0]

    def obj(v: np.ndarray) -> tuple[float, np.ndarray]:
        logits = logp - v @ mat
        top = logits.max()
        w = np.exp(logits - top)
        total = w.sum()
        g = rhs - mat @ (w / total)
        g[:-1] += v[:-1]
        return float(top + np.log(total) + rhs @ v + 0.5 * (v[:-1] @ v[:-1])), g

    opt = minimize(
        obj,
        np.zeros(len(rhs)),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * (len(rhs) - 1) + [(None, None)],
        options=dict(maxiter=1500, ftol=1e-15, gtol=1e-10, maxcor=20),
    )
    v = opt.x.copy()
    for _ in range(80):
        value, g = obj(v)
        free = (v > 0.0) | (g < 0.0)
        free[-1] = True
        if np.max(np.abs(g[free])) < 1e-9:
            break
        w = softmax(logp - v @ mat)
        b = mat[free]
        b = b - (b @ w)[:, None]
        h = (b * w) @ b.T
        h.flat[:: len(h) + 1] += 1.0
        h[-1, -1] -= 1.0 - 1e-14
        direction = np.zeros_like(v)
        direction[free] = -np.linalg.solve(h, g[free])
        for j in range(45):
            trial = v + direction * 2.0 ** (-j)
            trial[:-1] = np.maximum(trial[:-1], 0.0)
            descent = g @ (trial - v)
            if descent <= 0.0 and obj(trial)[0] <= value + 1e-4 * descent + 1e-14:
                v = trial
                break
        else:
            break

    g = obj(v)[1]
    refine = max(abs(g[-1]), np.max(np.abs(np.minimum(v[:-1], g[:-1])))) > 1e-7
    if refine:
        opt2 = minimize(
            obj,
            v,
            jac=True,
            method="SLSQP",
            bounds=[(0.0, None)] * (len(v) - 1) + [(None, None)],
            options=dict(maxiter=1000, ftol=1e-14),
        )
        v = opt2.x.copy()

    logits = logp - v @ mat

    def moment(delta: float) -> float:
        return float(softmax(logits - delta * m) @ m)

    step = 1.0
    for _ in range(80):
        if moment(-step) >= 0.0 and moment(step) <= 0.0:
            break
        step *= 2.0
    else:
        raise ArithmeticError("unable to bracket the forward constraint")
    v[-1] += brentq(moment, -step, step, xtol=1e-14)
    logits = logp - v @ mat
    w = softmax(logits)
    err = (mat @ w - rhs)[:-1]
    gap = float(w @ (logits - logsumexp(logits) - logp) + 0.5 * np.maximum(err, 0.0) @ np.maximum(err, 0.0) + obj(v)[0])
    if not (abs(gap) < 1e-6 and abs(w @ c - 1.0) < 1e-11):
        raise ArithmeticError(f"Soft-KL solver did not converge cleanly: gap={gap:.3e}, mean_err={abs(w @ c - 1.0):.3e}")

    grid = sd * np.linspace(-8.0, 8.0, 1201)
    q = ndtr((grid[:, None] - z + bw * bw / 2.0) / bw) @ w
    q = np.maximum.accumulate(np.clip(q, 0.0, 1.0))
    q[0], q[-1] = 0.0, 1.0
    x = np.exp(grid)
    x /= np.diff(q) @ ((x[1:] + x[:-1]) / 2.0)
    audit = dict(
        duality_gap=gap,
        mean_error=float(abs(w @ c - 1.0)),
        max_quote_violation=float(max(0.0, err.max())),
        iterations=int(opt.nit),
        refined=int(refine),
    )
    return (x, q), audit


def _parse_and_solve_base(
    snapshot: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, float, float, int, list[dict[str, Any]], dict[str, float]]:
    """Validate order-book snapshot and compute Soft-KL + martingale VWAP 2/3 base grid."""
    asof = _timestamp(snapshot["asof"])
    known_at = _timestamp(snapshot["known_at"])
    expiry = _timestamp(snapshot["expiry"])
    rate_known_at = _timestamp(snapshot["rate_known_at"])
    if not (known_at < asof < expiry) or rate_known_at >= asof:
        raise ValueError("invalid vintage or expiry: require known_at < asof < expiry and rate_known_at < asof")

    future = snapshot.get("future")
    if not isinstance(future, str) or not future.strip() or not future.isprintable():
        raise ValueError("expected a nonempty future identifier")
    if "symbol" in snapshot and not isinstance(snapshot["symbol"], str):
        raise ValueError("symbol must be a string")
    if "term" in snapshot and snapshot["term"] not in VALID_TERMS:
        raise ValueError("invalid term")
    f = _positive(snapshot["forward"], "forward")
    h = _positive(snapshot["sessions"], "sessions")
    df = _positive(snapshot["discount"], "discount")
    sd = _positive(snapshot["sd"], "sd")
    if (not h.is_integer() or df > 1.0 or not isinstance(snapshot.get("quotes"), list)
            or not snapshot["quotes"] or "raw_Q" in snapshot):
        raise ValueError("expect non-empty clean quotes, integer sessions >= 1, and 0 < discount <= 1")

    legs = []
    clean_quotes: list[dict[str, Any]] = []
    seen: set[tuple[str, float]] = set()
    for r in snapshot["quotes"]:
        if not isinstance(r, dict):
            raise ValueError("each quote must be a JSON object")
        if any(r.get(key, snapshot[key]) != snapshot[key] for key in ("future", "expiry")):
            raise ValueError("mixed contract in quotes")
        observed = _timestamp(r["known_at"])
        if observed > known_at:
            raise ValueError("quote is newer than the declared snapshot known_at")
        age = (asof - observed).total_seconds()
        k = _positive(r["strike"], "strike")
        b = _positive(r["bid"], "bid")
        a = _positive(r["ask"], "ask")
        side = r["side"]
        if not (0.0 < age <= 120.0) or side not in ("C", "P") or (side, k) in seen:
            raise ValueError("stale (>120s), future, duplicate, or invalid quote")
        if a < b or 2.0 * (a - b) > 0.25 * (a + b) + 1e-10:
            raise ValueError("crossed or wide (>25% relative spread) quote")
        seen.add((side, k))
        # Both premiums are present values. The solver operates in forward units.
        legs.append((k / f, side == "C", b / (f * df), a / (f * df)))
        clean_quotes.append({"side": side, "strike": k, "bid": b, "ask": a, "known_at": r["known_at"]})

    k_arr, call_arr, bid_arr, ask_arr = np.asarray(legs, float).T
    (x, q), audit = solve_soft_kl(k_arr, call_arr.astype(bool), bid_arr, ask_arr, sd)

    # The commodity VWAP horizon approximation is not used on the BTC clock.
    y = x.copy() if snapshot["symbol"] == "BTC" else np.exp(np.log(x) * np.sqrt(1.0 - 2.0 / (3.0 * h)))
    y *= f / (np.diff(q) @ ((y[1:] + y[:-1]) / 2.0))
    expected = float(np.diff(q) @ ((y[1:] + y[:-1]) / 2.0))
    if not (abs(expected / f - 1.0) < 1e-11 and (np.diff(y) > 0.0).all() and (np.diff(q) >= 0.0).all()):
        raise ArithmeticError("invalid output grid after VWAP 2/3 martingale normalization")

    return y, q, f, df, int(h), clean_quotes, audit


def _tilt_cdf(x: np.ndarray, c: np.ndarray, forward: float, target: float) -> tuple[np.ndarray, dict[str, float]]:
    """Tilt prior CDF to match exact target P(S_T > F) using smooth Esscher tilt."""
    x, c = np.asarray(x, float), np.asarray(c, float)
    if (
        x.ndim != 1
        or len(x) < 2
        or x.shape != c.shape
        or not np.isfinite(x).all()
        or not np.isfinite(c).all()
        or x[0] <= 0.0
        or c[0] != 0.0
        or c[-1] != 1.0
        or (np.diff(x) <= 0.0).any()
        or (np.diff(c) < 0.0).any()
        or isinstance(forward, bool)
        or not np.isfinite(forward)
        or forward <= 0.0
        or isinstance(target, bool)
        or not isinstance(target, (float, int, np.number))
        or not (0.0 < target < 1.0)
    ):
        raise ValueError("invalid digital view, prior, or tilt rule")

    m = np.diff(c)
    keep = m > 0.0
    q = m[keep]
    d = np.clip((x[1:] - forward) / np.diff(x), 0.0, 1.0)[keep]
    err = float(q @ d - target)
    if abs(err) < 2e-15:
        return c, dict(eta=0.0, kl=0.0, residual=abs(err))
    if not (d.min() < target < d.max()):
        raise ValueError("unattainable digital target")

    u = np.log((x[1:] + x[:-1])[keep] / (2.0 * forward))
    sd = np.sqrt(q @ ((u - q @ u) ** 2))
    stat = np.tanh(u / max(sd, 1e-12))
    logq = np.log(q)

    def mass(eta: float) -> np.ndarray:
        a = logq + eta * stat
        w = np.exp(a - a.max())
        return w / w.sum()

    def residual(eta: float) -> float:
        return float(mass(eta) @ (d - target))

    bound = -1.0 if err > 0.0 else 1.0
    for _ in range(80):
        if residual(bound) * bound >= 0.0:
            break
        bound *= 2.0
    else:
        raise ValueError("insufficient numerical support for tilt")

    eta = brentq(residual, min(0.0, bound), max(0.0, bound), xtol=1e-14)
    w = mass(eta)
    m[keep] = w
    post = np.r_[0.0, np.cumsum(m, dtype=np.longdouble)].astype(float)
    post /= post[-1]
    err = abs(float(1.0 - np.interp(forward, x, post) - target))
    if err >= 1e-12 or (np.diff(post)[~keep] != 0.0).any():
        raise ArithmeticError("projection error exceeds tolerance")
    active = w > 0.0
    kl = max(0.0, float(w[active] @ (np.log(w[active]) - logq[active])))
    return post, dict(eta=float(eta), residual=err, kl=kl)


def _check_vintage(snapshot: dict[str, Any], profile: dict[str, Any]) -> None:
    symbol = profile["symbol"]
    contract = snapshot["future"].split(".")[-1].upper()
    btc = symbol == "BTC"
    asof = _timestamp(snapshot["asof"])
    if btc:
        if not (contract == "BTC" or contract.startswith(("BTC-", "BTC_"))
                or (contract.startswith("BTC") and contract[3:].isdigit())):
            raise ValueError("BTC symbol and future do not match")
        utc = asof.astimezone(timezone.utc)
        cut = int(utc.strftime("%Y%m%d"))
        if utc <= _timestamp(profile["known_at"]):
            raise ValueError("asof predates the availability of BTC parameters")
        horizon = _timestamp(snapshot["expiry"]) - utc
        if (utc.hour, utc.minute, utc.second, utc.microsecond) != (8, 0, 0, 0) or horizon != timedelta(days=snapshot["sessions"]):
            raise ValueError("BTC requires exact 08:00 UTC to 08:00 UTC tenors")
    else:
        if not (contract.startswith(symbol) and contract[len(symbol):].isdigit()):
            raise ValueError("symbol and futures contract do not match")
        cut = int((asof.astimezone(_SHANGHAI_TZ) - timedelta(days=profile["lag"])).strftime("%Y%m%d"))
        if cut < max(profile["known"], 20241231):
            raise ValueError("forecast predates frozen parameters")
        days = (_timestamp(snapshot["expiry"]).astimezone(_SHANGHAI_TZ).date()
                - asof.astimezone(_SHANGHAI_TZ).date()).days
        bucket = "short" if days <= 4 else "main" if days <= 45 else "medium" if days <= 120 else "long"
        if snapshot["term"] != bucket:
            raise ValueError("term must match the commodity calendar-day bucket")
    if type(snapshot.get("feature_cut")) is not int or snapshot["feature_cut"] != cut:
        raise ValueError(f"wrong feature_cut, expected {cut}")
    for key in ("features_known_at", "daily_known_at"):
        observed = _timestamp(snapshot[key])
        if observed >= asof:
            raise ValueError(f"future feature vintage in {key}")
        if btc:
            if asof-observed > timedelta(hours=1):
                raise ValueError(f"stale BTC hourly vintage in {key}")
        else:
            lag = (asof.astimezone(_SHANGHAI_TZ).date() - observed.astimezone(_SHANGHAI_TZ).date()).days
            if lag < profile["lag"]:
                raise ValueError(f"future feature vintage in {key}")
            if lag > profile["lag"] + MAX_GAP:
                raise ValueError(f"stale daily vintage in {key}")


def _distribution_moments(x: np.ndarray, cdf: np.ndarray) -> dict[str, float]:
    """Exact moments of piecewise-uniform distribution on grid x with cumulative probabilities cdf."""
    w = np.diff(cdf)
    a, b = x[:-1], x[1:]
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    mean = float(w @ mid)
    dm = mid - mean
    var = float(w @ (dm**2 + half**2 / 3.0))
    std = float(np.sqrt(max(var, 0.0)))
    if std > 1e-12:
        skew = float((w @ (dm**3 + dm * half**2)) / (std**3))
        kurt = float((w @ (dm**4 + 2.0 * dm**2 * half**2 + half**4 / 5.0)) / (std**4))
    else:
        skew, kurt = 0.0, 3.0
    return dict(mean=mean, std=std, skew=skew, kurtosis=kurt)


def price_option_chain(
    price_grid: np.ndarray,
    cdf: np.ndarray,
    discount: float,
    quotes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Exact piecewise-uniform analytical option valuation for downstream portfolio optimizers.

    Guarantees exact put-call parity: Call(K) - Put(K) == discount * (E[S_T] - K).
    """
    x, c = _checked_law(price_grid, cdf)
    discount = _positive(discount, "discount")
    if discount > 1.0:
        raise ValueError("discount must not exceed 1")
    a = x[:-1]
    b = x[1:]
    dx = b - a
    w = np.diff(c)
    mid = 0.5 * (a + b)

    rows: list[dict[str, Any]] = []
    for q in quotes:
        side = q["side"]
        strike = _positive(q["strike"], "strike")
        bid = _positive(q["bid"], "bid")
        ask = _positive(q["ask"], "ask")
        if bid > ask:
            raise ValueError("bid must not exceed ask")
        q_mid = 0.5 * (bid + ask)

        if side == "C":
            full = (strike <= a) * (mid - strike)
            partial = ((a < strike) & (strike < b)) * ((b - strike) ** 2 / (2.0 * dx))
            expected_payoff = float(w @ (full + partial))
            itm_prob = float(1.0 - np.interp(strike, x, c))
        elif side == "P":
            full = (strike >= b) * (strike - mid)
            partial = ((a < strike) & (strike < b)) * ((strike - a) ** 2 / (2.0 * dx))
            expected_payoff = float(w @ (full + partial))
            itm_prob = float(np.interp(strike, x, c))
        else:
            raise ValueError(f"invalid option side: {side!r}")

        fair = float(discount * expected_payoff)
        edge_mid = fair - q_mid
        buy_edge = fair - ask
        sell_edge = bid - fair
        if buy_edge > 1e-12:
            signal = "BUY"
        elif sell_edge > 1e-12:
            signal = "SELL"
        else:
            signal = "HOLD"

        rows.append(
            dict(
                side=side,
                strike=strike,
                bid=bid,
                ask=ask,
                mid=q_mid,
                spread_pct=float((ask - bid) / q_mid) if q_mid > 0 else 0.0,
                model_fair_value=fair,
                expected_payoff=expected_payoff,
                itm_prob=itm_prob,
                edge_vs_mid=edge_mid,
                buy_edge=buy_edge,
                sell_edge=sell_edge,
                signal=signal,
            )
        )
    return rows


def price_event(price_grid: np.ndarray, cdf: np.ndarray, event: dict[str, Any]) -> dict[str, Any]:
    """Price a binary threshold or range event and compute fee-adjusted Half-Kelly sizing."""
    price_grid, cdf = _checked_law(price_grid, cdf)
    if not isinstance(event, dict) or set(event) - {"above", "below", "interval", "low", "high", "market_prob", "fee"}:
        raise ValueError("unknown event fields")

    def num(v: Any) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(float(v)):
            raise ValueError("finite numeric value required")
        return float(v)

    keys = set(event) - {"market_prob", "fee"}
    if keys == {"above"}:
        p = 1.0 - float(np.interp(num(event["above"]), price_grid, cdf))
    elif keys == {"below"}:
        p = float(np.interp(num(event["below"]), price_grid, cdf))
    elif keys in ({"interval"}, {"low", "high"}):
        pair = event["interval"] if "interval" in event else [event["low"], event["high"]]
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("interval must contain two prices [low, high]")
        lo, hi = map(num, pair)
        if lo >= hi:
            raise ValueError("interval low must be strictly less than high")
        p = float(np.interp(hi, price_grid, cdf) - np.interp(lo, price_grid, cdf))
    else:
        raise ValueError("event must specify one of: above, below, interval, or (low, high)")

    fee = num(event.get("fee", 0.0))
    if not 0.0 <= fee < 1.0:
        raise ValueError("invalid fee")
    out: dict[str, Any] = dict(model_prob=p)
    if "market_prob" in event and event["market_prob"] is not None:
        m = num(event["market_prob"])
        if not 0.0 <= m <= 1.0:
            raise ValueError("invalid market_prob")
        edge = p - m
        cost = (m if edge > 0.0 else 1.0 - m) + fee
        active = 0.0 < m < 1.0 and 0.0 < cost < 1.0 and abs(edge) > fee + 1e-14
        half_kelly = min(0.05, 0.5 * (abs(edge) - fee) / (1.0 - cost)) if active else 0.0
        out.update(
            market_prob=m,
            fee=fee,
            edge=edge,
            half_kelly=half_kelly,
            side=("YES" if edge > 0.0 else "NO") if active else "SKIP",
        )
    return out


def predict_distribution(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Infer a price law from one normalized quote book and its matching factor profile."""
    if not isinstance(snapshot, dict):
        raise ValueError("snapshot must be a JSON object")
    if snapshot.get("model_config", {}) != {} or "view_known_at" in snapshot:
        raise ValueError("this release has one frozen model and no override modes")
    symbol = snapshot.get("symbol")
    profile = get_parameters(symbol)
    if symbol != profile["symbol"]:
        raise ValueError("snapshot symbol must use upper-case letters")
    if not isinstance(snapshot.get("future"), str):
        raise ValueError("a futures contract identifier is required")
    factors = factor_adjustment(symbol, snapshot["features"], snapshot["sessions"], snapshot["term"])
    _check_vintage(snapshot, profile)
    btc = symbol == "BTC"
    x, q_base, f, df, sessions, clean_quotes, solver_audit = _parse_and_solve_base(snapshot)
    # BTC supervision uses the last spot close, not the futures price.
    threshold = _positive(snapshot["spot"], "spot") if btc else f
    prior_up = float(1.0 - np.interp(f, x, q_base))
    threshold_up = float(1.0 - np.interp(threshold, x, q_base))
    prior_mean = float(np.diff(q_base) @ ((x[:-1] + x[1:]) / 2.0))
    delta_logit = factors["delta_logit"]
    if delta_logit != 0.0:
        if not 0 < threshold_up < 1:
            raise ValueError("adjustment threshold outside the probability support")
        target = float(expit(logit(threshold_up) + delta_logit))
        cdf_post, tilt_audit = _tilt_cdf(x, q_base, threshold, target)
    else:
        cdf_post = q_base
        tilt_audit = dict(eta=0.0, kl=0.0, residual=0.0)
    adjusted = tilt_audit["eta"] != 0.0
    measure = "futures_directional" if adjusted else ("risk_neutral" if btc else "risk_neutral_vwap")
    model_label = "Soft-KL" if btc else "Soft-KL + VWAP 2/3"
    if adjusted:
        model_label += " + extended_global (Esscher)"

    # 3. Discrete grid & summary statistics
    bin_mid = 0.5 * (x[:-1] + x[1:])
    bin_prob = np.diff(cdf_post)
    density = bin_prob / np.diff(x)
    pdf = np.r_[density, density[-1]]
    moments = _distribution_moments(x, cdf_post)

    q_levels = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    quantiles = {f"p{lvl:02d}": float(np.interp(lvl / 100.0, cdf_post, x)) for lvl in q_levels}
    up_prob = float(1.0 - np.interp(f, x, cdf_post))

    # 4. Exact analytical option valuation for downstream optimizer
    valuation = price_option_chain(x, cdf_post, df, clean_quotes)

    # 5. Optional binary/range event pricing
    event_out = None
    if snapshot.get("event") is not None:
        event_out = price_event(x, cdf_post, snapshot["event"])

    result: dict[str, Any] = dict(
        schema_version=SCHEMA_VERSION,
        project=PROJECT_NAME,
        metadata=dict(
            future=snapshot["future"],
            symbol=snapshot.get("symbol"),
            term=snapshot.get("term"),
            asof=snapshot["asof"],
            expiry=snapshot["expiry"],
            forward=f,
            discount=df,
            sessions=sessions,
            model=model_label,
            measure=measure,
            direction_mode=MODEL,
            resolved_direction_model=MODEL,
            parameter_source=profile["source"],
            adjustment_threshold=threshold,
            short_fallback=factors["status"] == "disabled_horizon",
            lag=0 if btc else profile["lag"],
            tilt="esscher" if adjusted else "none",
            directional_adjustment=adjusted,
            delta_logit=delta_logit,
        ),
        summary=dict(
            mean=moments["mean"],
            std=moments["std"],
            skew=moments["skew"],
            kurtosis=moments["kurtosis"],
            prior_mean=prior_mean,
            prior_up_prob=prior_up,
            up_forward_prob=up_prob,
            width50=quantiles["p75"] - quantiles["p25"],
            width90=quantiles["p95"] - quantiles["p05"],
            quantiles=quantiles,
        ),
        grid=dict(
            n_nodes=int(len(x)),
            n_bins=int(len(bin_mid)),
            price=x.tolist(),
            cdf=cdf_post.tolist(),
            pdf=pdf.tolist(),
            bin_mid=bin_mid.tolist(),
            bin_prob=bin_prob.tolist(),
        ),
        option_valuation=valuation,
        audit=dict(
            factors=factors,
            threshold_prior_up=threshold_up,
            threshold_posterior_up=float(1.-np.interp(threshold, x, cdf_post)),
            solver=solver_audit,
            tilt=tilt_audit,
            n_quotes=len(clean_quotes),
            bin_prob_sum=float(bin_prob.sum()),
        ),
    )
    if event_out is not None:
        result["event_quote"] = event_out
    return result


def predict_batch(
    snapshots: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run batch predictions over a list of standardized input snapshots."""
    return [predict_distribution(item) for item in snapshots]
