"""Research-only paired directional replay. Run with python -B -m tools.round3."""
from __future__ import annotations

import gzip
import json
import os
from itertools import product

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

from model.daily import NAMES, feature_matrix, make_panel
from tools.fit_ticks import BASE_FACTORS, KEY, load_panel
from tools.hierarchy import ROOTS, SECTOR, Training
from tools.hierarchy_replay import WORK, METRICS, TEST_FROM, scores, tilt
from tools.tick_inputs import BARS

BASE = "hierarchical_dir_gated"
METHODS = ["q", BASE, "gated_plus_opt_micro", "gated_plus_cs_carry",
           "gated_plus_all_new", "vendor_half", "vendor_q"]
OPT = ["opt_skew", "opt_kurt", "opt_log_iv_rv", "opt_spread_diff"]
CS = [s for s in NAMES if s.startswith("cs_")] + ["carry_roll_yield"]
VENDOR = "vendor_assumed_lag"


def save(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(WORK / f"round3_{name}.csv", index=False, encoding="utf-8-sig")


def moments(x: np.ndarray, c: np.ndarray, f: float) -> tuple[float, float]:
    # Two-node Gaussian quadrature within each constant-density price bin.
    mid = (x[1:] + x[:-1]) / 2
    h = np.diff(x) / np.sqrt(12)
    r = np.log(np.r_[mid-h, mid+h] / f)
    w = np.tile(np.diff(c)/2, 2)
    u = r - w @ r
    z = u / np.sqrt(w @ (u*u))
    return float(w @ z**3), float(w @ z**4 - 3)


def factors(d: pd.DataFrame) -> None:
    if not (d[["call_time","put_time"]].gt(53580) &
            d[["call_time","put_time"]].le(53700)).all().all():
        raise ValueError("anchor times")
    assert (pd.to_datetime(d.rate_source) < pd.to_datetime(d.day.astype(str))).all()
    d[OPT[:2]] = [moments(b.price,b.cdf,b.F) for b in d.itertuples()]
    d[OPT[2]] = np.log(d.sd / np.sqrt(d.sessions) / d.rv_20.where(d.rv_20 > 0))
    d[OPT[3]] = 2*((d.ca-d.cb)/(d.ca+d.cb) - (d.pa-d.pb)/(d.pa+d.pb))
    grid = []
    vendor = d.clock.eq(VENDOR)
    assert ((pd.to_datetime(d.end[vendor].astype(str))+pd.Timedelta(days=7))
            == pd.to_datetime(d.ready[vendor].astype(str))).all()
    for symbol in ROOTS:
        history = {}
        for path in BARS.glob("*_"+symbol+"[0-9][0-9][0-9][0-9].json.gz"):
            with gzip.open(path, "rt", encoding="utf-8") as src:
                item = json.load(src)
            history[item["code"].upper()] = item["bars"]
        p = make_panel(symbol, history, int(d.end.max()))
        g = d[d.symbol.eq(symbol)]
        i = p.day.searchsorted(g.day)-1
        assert np.array_equal(p.day[i], g.feature_day)
        if vendor.loc[g.index].any():
            assert vendor.loc[g.index].all()
            e = p.day.searchsorted(g.end)
            j = [p.codes.index(code) for code in g.code]
            assert np.array_equal(p.day[e],g.end)
            assert np.array_equal(p.settle[e,j],g.settle), symbol
        # No option coverage or future settlement eligibility filter on peers.
        dates = np.flatnonzero(np.isin(p.day,d.feature_day))
        liquid = p.good[dates] & (p.interest[dates]>0)
        eligible = liquid & p.ready[dates]
        use = eligible.any(axis=1)
        lead = np.where(eligible,p.volume[dates],-1).argmax(axis=1)
        x,_ = feature_matrix(p,dates[use],lead[use])
        values = np.full((len(dates),4),np.nan)
        values[use,:3] = x[:,[0,2,6]]
        both = liquid.sum(axis=1)>=2
        a,b = np.argsort(np.where(liquid[both],p.month,np.inf),axis=1)[:,:2].T
        t = dates[both]
        values[both,3] = 12*np.log(p.close[t,a]/p.close[t,b])/(p.month[b]-p.month[a])
        grid.append(pd.DataFrame(values,columns=CS).assign(symbol=symbol,feature_day=p.day[dates]))
    peers = pd.concat(grid,ignore_index=True)
    for name in CS[:3]:
        group = peers.groupby("feature_day")[name]
        peers[name] = (group.rank()-1)/(group.transform("count")-1).replace(0,np.nan)-.5
    d[CS] = d[["symbol","feature_day"]].merge(peers,how="left",validate="m:1")[CS].to_numpy()
    print("coverage",d[OPT+CS].count().to_dict(),"different carry",
          (abs(d.carry-d[CS[-1]])>1e-10).sum(), "vendor",vendor.sum(),flush=True)


def replay() -> pd.DataFrame:
    panel = load_panel()
    d = panel.data
    factors(d)
    fields = [*KEY,"clock","band","feature_day","ready","F","settle","q_up",*OPT,*CS]
    save(d[fields],"features")
    base = d[BASE_FACTORS].to_numpy(dtype=float)
    designs = [np.column_stack([base,d[extra]]) for extra in ([],OPT,CS,OPT+CS)]
    np.testing.assert_allclose(panel.x,designs[2],rtol=0,atol=1e-14)
    designs[2] = panel.x
    rows = []
    for n,idx in panel.vintages(TEST_FROM):
        sub = d.iloc[idx]
        assert n and panel.ready[n-1] < sub.day.min() and sub.feature_day.lt(sub.day).all()
        row = sub[fields].copy()
        row["market_last_ready"] = panel.ready[n-1]
        row["market_n"] = n
        deltas = [np.zeros(len(idx))]
        for matrix in designs:
            tr = Training(matrix[:n],panel.ids[:n],panel.offset[:n],panel.y[:n])
            delta = tr.fit().delta(tr.transform(matrix[idx]),panel.ids[idx])
            deltas.append(np.where(sub.is_short,0.,delta))
        for strength in (.5,0.):
            deltas.append(deltas[1]*np.where(sub.clock.eq(VENDOR),strength,1.))
        for method,delta in zip(METHODS,deltas,strict=True):
            row[method+"_delta"] = delta
            row[[method+"_"+k for k in METRICS]] = np.array([
                scores(b.price,tilt(b.price,b.cdf,b.F,v),b.F,b.settle)
                for b,v in zip(sub.itertuples(),delta,strict=True)])
        rows.append(row)
    df = pd.concat(rows).sort_values(KEY).reset_index(drop=True)
    old = pd.read_csv(WORK/"ablation_pairs.csv").sort_values(KEY).reset_index(drop=True)
    assert (len(df),df.symbol.nunique(),df.end.nunique()) == (1101,45,78)
    for col in KEY+["clock","band","feature_day","ready","market_last_ready","market_n"]:
        assert np.array_equal(df[col],old[col]),col
    for col in ["q_up",*[m+"_"+k for m,k in product(METHODS[:2],METRICS)]]:
        np.testing.assert_allclose(df[col],old[col],atol=1e-12,rtol=0)
    return df


def compare(df: pd.DataFrame, scope: str) -> pd.DataFrame:
    w = 1/(df.symbol.nunique()*df.groupby("symbol").symbol.transform("size"))
    n = df.end.nunique()
    signs = np.random.default_rng(4117).choice([-1.,1.],size=(40000,n))
    rows = []
    for ref,m,k in product(METHODS[:2],METHODS,METRICS):
        a,b = df[ref+"_"+k],df[m+"_"+k]
        diff = b-a
        avg = w@diff
        cluster = (w*(diff-avg)).groupby(df.end).sum().to_numpy()
        lo,hi = avg+np.quantile(signs@cluster*np.sqrt(n/(n-1)),[.025,.975])
        rows.append(dict(scope=scope,reference=ref,method=m,metric=k,score=w@b,
                         delta=avg,low95=lo,high95=hi,improved=(diff.groupby(df.symbol).mean()<0).sum(),
                         improvement_pct=-100*avg/abs(w@a),books=len(df),symbols=df.symbol.nunique(),dates=n))
    return pd.DataFrame(rows)


def main() -> None:
    df = replay()
    df["exchange"] = df.future.str.split(".").str[0]
    df["sector"] = df.symbol.map(SECTOR)
    save(df,"pairs")
    cols = [m+"_"+k for m,k in product(METHODS,METRICS)]
    assert np.isfinite(df[cols]).all().all()
    groups = df.groupby(["symbol","exchange","clock","sector"])
    save(groups.agg(books=("day","size"),dates=("end","nunique")).join(groups[cols].mean()).reset_index(),"summary")
    result = compare(df,"all")
    save(result,"comparisons")
    v = df.clock.eq(VENDOR)
    scopes = {"vendor":df[v],"official":df[~v],**dict(tuple(df.groupby("exchange"))),
              **dict(tuple(df.groupby("band")))}
    save(pd.concat([compare(g,s) for s,g in scopes.items()]),"subgroups")
    print(result.iloc[:21,:8].to_string(index=False))


if __name__ == "__main__":
    main()
