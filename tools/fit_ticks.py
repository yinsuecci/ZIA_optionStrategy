"""Independent offset-logit fits using the common option-book solver, not a daily proxy."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.daily import NAMES
from model.engine import _tilt_cdf
from model.factors import DIRECTORY, MODEL
from tools.tick_inputs import build, KEY

WORK = ROOT / ".private/tick_fit"
REPORT = ROOT / "validation"
L2 = 100.
MIN_ROLL = 5
SMALL = 20
FREEZE = 20241225
START = 20250101
Record = dict[str, Any]


@dataclass(frozen=True)
class Fit:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def delta(self, x: np.ndarray) -> np.ndarray:
        z = np.nan_to_num((x-self.mean)/self.scale).clip(-3.,3.)
        return np.clip(z@self.weights,-.24,.24)


def fit(x: np.ndarray, offset: np.ndarray, y: np.ndarray) -> Fit:
    """Sum of issue-level Bernoulli losses plus L2/2 times squared slope norm."""
    valid = np.isfinite(x)
    count = valid.sum(axis=0)
    if valid[:,22:25].any() or not len(x):
        raise ValueError("no peers or empty fits allowed")
    mean = np.nansum(x,axis=0)/np.maximum(count,1)
    centered = np.where(valid,x-mean,0.)
    scale = np.sqrt(np.sum(centered**2,axis=0)/np.maximum(count,1))
    live = (scale>1e-10) & (count>=2)
    scale[~live] = 1.
    z = (centered/scale).clip(-3.,3.)[:,live]
    beta = np.zeros(len(NAMES))
    if not live.any():
        return Fit(mean,scale,beta)

    # The Hessian is positive definite because every coefficient is penalized.
    w = beta[live]
    for _ in range(40):
        p = expit(offset+z@w)
        grad = z.T@(p-y)+L2*w
        if np.max(np.abs(grad)) < 1e-8:
            break
        hess = (z.T*(p*(1-p)))@z + L2*np.eye(len(w))
        w -= np.linalg.solve(hess,grad)
    else:
        raise ArithmeticError("offset-logit fit failed the gradient check")
    beta[live] = w
    return Fit(mean,scale,beta)


def crps(x: np.ndarray, cdf: np.ndarray, y: float) -> float:
    """Exact CRPS of the engine's piecewise-linear CDF, including outside-grid labels."""
    width = np.diff(x)
    lo = cdf[:-1]
    hi = cdf[1:]
    # Integral of CDF^2 everywhere on the grid, plus integral of 1-2*CDF above y.
    full = width @ ((lo**2+lo*hi+hi**2)/3.)
    tail = np.clip(x[1:]-y,0.,width)
    return float(full + tail @ (1.-2.*hi+(hi-lo)*tail/width) + max(0.,x[0]-y,y-x[-1]))


def scores(r: Any, delta: float) -> tuple[float,float,float]:
    target = float(expit(logit(r.q_up)+delta))
    cdf = r.cdf if delta==0 else _tilt_cdf(r.price,r.cdf,r.F,target)[0]
    return target, crps(r.price,cdf,r.settle)/r.F, (target-int(r.settle>r.F))**2


def profile(g: pd.DataFrame, x: np.ndarray, coef: Fit) -> Record:
    if g.symbol.nunique()!=1 or not np.any(coef.weights[:22]) or (coef.weights[22:25]!=0.).any():
        raise ValueError("invalid per-product fit")
    symbol = g.symbol.iat[0]
    # Digest only predictor/target inputs of this product, excluding legacy CS ranks.
    columns = KEY+["feature_day","ready","F","q_up","settle",*NAMES]
    digest = sha256(g[columns].to_csv(index=False,lineterminator="\n").encode()).hexdigest()
    ready = int(g.ready.max())
    return dict(symbol=symbol, model=MODEL, source="commodity_independent_tick",
                known=ready, lag=1, names=NAMES, mean=coef.mean.tolist(),scale=coef.scale.tolist(),
                weights=coef.weights.tolist(), z_clip=3., delta_clip=.24,
                fit=dict(rows=len(g),origins=g.day.nunique(),contracts=g.future.nunique(),
                         settlement_dates=g.end.nunique(),first=int(g.day.min()),last=int(g.day.max()),
                         last_expiry=int(g.end.max()),through=ready, l2=L2,loss="sum_log_loss",
                         clocks=g.clock.value_counts().to_dict(),
                         dated_contracts=sorted(g.code.unique().tolist()),
                         feature_origins=np.isfinite(x).sum(axis=0).tolist(),input_digest=digest,
                         small_sample=bool(g.end.nunique()<SMALL)),
                target="Same futures contract settlement on option expiry > book forward",
                baseline="14:55 BBO Soft-KL + VWAP 2/3")


def evaluate(g: pd.DataFrame, old: Fit) -> tuple[Record,list[Record]]:
    g = g.sort_values(["day","end","future"]).reset_index(drop=True)
    if g.symbol.nunique()!=1 or (g.ready<g.end).any() or (g.feature_day>=g.day).any():
        raise ValueError("invalid product or time boundary")
    x = g[list(NAMES)].to_numpy(dtype=float)
    legacy_x = x.copy()
    legacy_x[:,22:25] = g[["legacy_"+c for c in NAMES[22:25]]]
    old_shift = old.delta(legacy_x)
    local_shift = old.delta(x)
    offset = logit(g.q_up.to_numpy())
    target = (g.settle>g.F).to_numpy(dtype=float)
    ready = g.ready.to_numpy()
    ends = g.end.to_numpy()
    rows = []
    cache: dict[int,tuple[int,int,Fit]] = {}
    for i,r in enumerate(g.itertuples(index=False)):
        if r.day<START:
            continue
        common = dict(symbol=r.symbol,future=r.future,day=r.day,end=r.end,band=r.band,sessions=r.sessions,
                      feature_day=r.feature_day,ready=r.ready,clock=r.clock,forward=r.F,settlement=r.settle,
                      n_legs=r.n_legs,actual_up=int(r.settle>r.F))
        for key,shift in (("q",0.),("shared",old_shift[i]),("shared_local",local_shift[i])):
            common[key+"_up"],common[key+"_crps"],common[key+"_brier"] = scores(r,shift)
        for mode,limit in (("frozen",FREEZE),("rolling",r.day-1)):
            mask = ready<=limit
            if not mask.any():
                continue
            last = int(ready[mask].max())
            if last not in cache:
                n = len(np.unique(ends[mask]))
                cache[last] = (int(mask.sum()),n,fit(x[mask],offset[mask],target[mask]))
            size,n,model = cache[last]
            if mode=="rolling" and n<MIN_ROLL:
                continue
            if last>=r.day or ends[mask].max()>=r.day:
                raise ValueError("label leakage")
            shift = float(model.delta(x[i]))
            p,c,b = scores(r,shift)
            rows.append(dict(**common,mode=mode,train_n=size,train_expiries=n,train_last_ready=last,
                             independent_up=p,independent_crps=c,independent_brier=b))
    return profile(g,x,fit(x,offset,target)),rows


def summarize(pairs: pd.DataFrame, profiles: list[Record]) -> pd.DataFrame:
    report = []
    metric_cols = [k+"_"+m for k in ("q","shared","shared_local","independent") for m in ("crps","brier")]
    for mode in ("frozen","rolling"):
        for p in profiles:
            s = p["symbol"]
            z = pairs[(pairs.symbol==s)&(pairs["mode"]==mode)]
            values = z[metric_cols].mean().to_dict()
            report.append(dict(symbol=s,mode=mode,fit_rows=p["fit"]["rows"],
                               fit_expiries=p["fit"]["settlement_dates"],last_expiry=p["fit"]["last_expiry"],
                               train_min=z.train_expiries.min(),test_n=len(z),test_expiries=z.end.nunique(),
                               start=z.day.min(),last=z.day.max(),**values,
                               crps_pct=100*(values["independent_crps"]/values["shared_crps"]-1),
                               brier_delta=values["independent_brier"]-values["shared_brier"]))
    return pd.DataFrame(report)


def main() -> None:
    old = json.loads((REPORT/"shared_reference_AU.json").read_text(encoding="utf-8"))
    if old["known"]!=FREEZE or old["names"]!=list(NAMES) or old["source"]!="commodity_shared":
        raise ValueError("expected original frozen lag-1 common weights")
    base = Fit(*(np.asarray(old[k]) for k in ("mean","scale","weights")))
    books = pd.read_parquet(WORK/"books.parquet")
    if books.duplicated(KEY).any() or not (books.day<books.end).all():
        raise ValueError("duplicate forecast or invalid maturity")
    inputs = build(books)
    known = inputs[(inputs.ready>0)&(inputs.feature_day>0)].copy()
    print("anchors, unknown label clock, missing factors after clock filter, retained:",
          len(inputs),sum(inputs.ready==0),sum((inputs.ready>0)&(inputs.feature_day==0)),len(known),flush=True)
    profiles = []
    records = []
    for _,g in known.groupby("symbol"):
        profile_data,rows = evaluate(g,base)
        profiles.append(profile_data)
        records.extend(rows)
    products = {p.stem for p in DIRECTORY.glob("*.json")} - {"BTC"}
    if (len(products)!=46 or products!={p["symbol"] for p in profiles}
            or len({tuple(p["weights"]) for p in profiles})!=46):
        raise ValueError("expected 46 genuinely distinct fits")
    pairs = pd.DataFrame(records)
    stats = summarize(pairs,profiles)
    if pairs.duplicated(["mode",*KEY]).any() or not (pairs.train_last_ready<pairs.day).all():
        raise ValueError("invalid evaluation windows")
    for mode,v in stats[stats.test_n>0].groupby("mode"):
        print(mode,len(v),v.test_n.sum(),v.test_expiries.sum(),(v.crps_pct<0).sum(),(v.brier_delta<0).sum(),
              ((v.crps_pct<0)&(v.brier_delta<0)).sum())
        print(v.loc[:,"q_crps":].mean().to_string())
    inputs.drop(columns=["price","cdf"]).to_parquet(WORK/"inputs.parquet",index=False)
    stats.to_csv(REPORT/"tick_summary.csv",index=False,encoding="utf-8-sig")
    pairs.to_csv(WORK/"pairs.csv",index=False,encoding="utf-8-sig")
    for p in profiles:
        dest = DIRECTORY/(p["symbol"]+".json")
        tmp = dest.with_suffix(".tick.tmp")
        tmp.write_text(json.dumps(p,allow_nan=False,indent=2)+"\n",encoding="utf-8")
        tmp.replace(dest)


if __name__=="__main__":
    main()
