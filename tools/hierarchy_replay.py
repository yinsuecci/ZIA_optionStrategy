"""Walk-forward comparison on matched, reconstructed local option BBO observations."""
from __future__ import annotations

from collections.abc import Iterator
from itertools import product
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import fit_ticks as ref
from tools.hierarchy import PARENT, ROOTS, SECTOR, Training

OUT = ref.REPORT
WORK = ROOT / ".private/hierarchy"
FACTORS = [c for c in ref.NAMES if not c.startswith("cs_")]
MODELS = ("shared","independent","hierarchical","pooled","no_sector","q")
PENALTIES = (100.,400.,1600.)
TUNE_FROM = 20230101
TEST_FROM = ref.START
Record = dict[str,Any]


class Panel:
    def __init__(self, data: pd.DataFrame) -> None:
        self.data = data.sort_values(["ready",*ref.KEY]).reset_index(drop=True)
        d = self.data
        if (d.duplicated(ref.KEY).any() or not ((d.feature_day>0)&(d.feature_day<d.day)&
                (d.day<d.end)&(d.end<=d.ready)&(d.q_up>0)&(d.q_up<1)).all()):
            raise ValueError("invalid event or vintage")
        self.x = d[FACTORS].to_numpy(dtype=float)
        self.ids = np.array([ROOTS.index(s) for s in d.symbol])
        self.offset = logit(d.q_up.to_numpy())
        self.y = (d.settle>d.F).to_numpy(dtype=float)
        self.ready = d.ready.to_numpy()

    def vintages(self, start: int) -> Iterator[tuple[int,np.ndarray]]:
        # A market-wide fit changes whenever another settlement version becomes visible.
        pending = np.flatnonzero(self.data.day.to_numpy()>=start)
        counts = np.searchsorted(self.ready,self.data.day.to_numpy()[pending],side="left")
        for n in np.unique(counts):
            ix = pending[counts==n]
            known = self.data.iloc[:n].groupby("symbol").end.nunique()
            ix = ix[self.data.symbol.iloc[ix].map(known).fillna(0).to_numpy()>=ref.MIN_ROLL]
            if len(ix):
                if self.ready[n-1]>=self.data.day.iloc[ix].min():
                    raise ValueError("future settlement used")
                yield int(n),ix

    def training(self,n: int) -> Training:
        return Training(self.x[:n],self.ids[:n],self.offset[:n],self.y[:n])


def tune(data: pd.DataFrame) -> tuple[float,float]:
    # No post-cutoff targets, not even as inner validation labels.
    p = Panel(data.loc[data.ready<TEST_FROM])
    candidates = list(product(PENALTIES,repeat=2))
    records = []
    for n,ix in p.vintages(TUNE_FROM):
        train = p.training(n)
        z = train.transform(p.x[ix])
        part = p.data.loc[ix,["day","ready","symbol","end"]].copy()
        for j,pen in enumerate(candidates):
            eta = p.offset[ix]+train.fit(*pen).delta(z,p.ids[ix])
            part[str(j)] = np.logaddexp(0.,eta)-p.y[ix]*eta
        records.append(part)
    trials = pd.concat(records)
    loss = trials.groupby("symbol")[[str(i) for i in range(len(candidates))]].mean().mean().to_numpy()
    best = int(np.argmin(loss))
    table = pd.DataFrame(candidates,columns=["sector_l2","product_l2"])
    table["log_loss"] = loss
    table["selected"] = table.index==best
    table["origins"] = len(trials)
    table["symbols"] = trials.symbol.nunique()
    table["latest_label"] = trials.ready.max()
    table.to_csv(OUT/"hierarchy_tuning.csv",index=False)
    print(table.to_string(index=False),flush=True)
    return candidates[best]


def baselines(data: pd.DataFrame) -> pd.DataFrame:
    source = json.loads((OUT/"shared_reference_AU.json").read_text(encoding="utf-8"))
    if source["known"]!=ref.FREEZE or source["names"]!=list(ref.NAMES) or source["source"]!="commodity_shared":
        raise ValueError("wrong frozen reference")
    old = ref.Fit(*(np.asarray(source[k]) for k in ("mean","scale","weights")))
    records: list[Record] = []
    for _,g in data.groupby("symbol"):
        _,rows = ref.evaluate(g,old)
        records.extend(r for r in rows if r["mode"]=="rolling")
    result = pd.DataFrame(records).sort_values(ref.KEY).reset_index(drop=True)
    # If the original paired run exists, require the same rows and baseline scores.
    saved = ref.WORK/"pairs.csv"
    if saved.exists():
        prev = pd.read_csv(saved)
        prev = prev[prev["mode"]=="rolling"].sort_values(ref.KEY).reset_index(drop=True)
        pd.testing.assert_frame_equal(result,prev,atol=1e-11,rtol=1e-12)
    return result


def run(data: pd.DataFrame, penalties: tuple[float,float]) -> pd.DataFrame:
    panel = Panel(data)
    methods = {"hierarchical":penalties, "pooled":(None,None),"no_sector":(None,penalties[1])}
    rows = []
    for n,idx in panel.vintages(TEST_FROM):
        window = panel.training(n)
        z = window.transform(panel.x[idx])
        sub = panel.data.iloc[idx]
        row = sub[ref.KEY].copy()
        row["market_n"] = n
        row["market_last_ready"] = panel.ready[n-1]
        for key,pen in methods.items():
            model = window.fit(*pen)
            delta = model.delta(z,panel.ids[idx])
            if key=="hierarchical":
                row["market_logit"] = z@model.market
                row["sector_logit"] = (z*model.sector[PARENT[panel.ids[idx]]]).sum(axis=1)
                row["product_logit"] = (z*model.product[panel.ids[idx]]).sum(axis=1)
                row["delta_logit"] = delta
            scores = [ref.scores(r,float(dx)) for r,dx in zip(sub.itertuples(),delta,strict=True)]
            row[[key+"_"+col for col in ("up","crps","brier")]] = np.array(scores)
        rows.append(row)
    result = baselines(data).merge(pd.concat(rows),how="outer",on=ref.KEY,validate="1:1",indicator=True)
    if not result["_merge"].eq("both").all() or not result.market_last_ready.lt(result.day).all():
        raise ValueError("unmatched test rows or early settlement")
    result["sector"] = result.symbol.map(SECTOR)
    parts = result[["market_logit","sector_logit","product_logit"]].sum(axis=1)
    np.testing.assert_allclose(parts.clip(-.24,.24),result.delta_logit,atol=1e-12)
    np.testing.assert_allclose(expit(logit(result.q_up)+result.delta_logit),result.hierarchical_up,atol=1e-12)
    return result.drop(columns=["_merge"])


def summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for symbol in ROOTS:
        g = df[df.symbol==symbol]
        r = dict(symbol=symbol,sector=SECTOR[symbol],test_n=len(g),test_expiries=g.end.nunique(),
                 start=g.day.min(),last=g.day.max(),train_min=g.train_expiries.min())
        for loss in ("crps","brier"):
            for m in MODELS:
                name = m+"_"+loss
                r[name] = g[name].mean()
            for m in ("shared","independent","pooled","no_sector"):
                h,baseline = r["hierarchical_"+loss],r[m+"_"+loss]
                r[loss+"_vs_"+m] = h-baseline
                if loss=="crps":
                    r["crps_pct_vs_"+m] = 100.*(h/baseline-1)
        rows.append(r)
    return pd.DataFrame(rows)


def comparisons(df: pd.DataFrame) -> pd.DataFrame:
    # Fixed product weights; all forecasts sharing one expiry date receive one wild sign.
    rows = []
    w = 1./(df.symbol.nunique()*df.groupby("symbol").symbol.transform("size"))
    dates = df.end.nunique()
    rng = np.random.default_rng(4117)
    signs = rng.choice([-1.,1.],size=(40000,dates))
    for model in ("shared","independent","pooled","no_sector","q"):
        for metric in ("crps","brier"):
            other = df[model+"_"+metric]
            h = df["hierarchical_"+metric]
            diff = h-other
            avg = w@diff
            by_date = (w*(diff-avg)).groupby(df.end).sum().to_numpy()
            perturb = signs@by_date*np.sqrt(dates/(dates-1))
            lo,hi = avg+np.quantile(perturb,[.025,.975])
            rows.append(dict(reference=model,metric=metric,reference_score=w@other,hierarchical_score=w@h,
                             delta=avg,percent=100.*avg/(w@other),low95=lo,high95=hi,
                             improved=int((diff.groupby(df.symbol).mean()<0.).sum()),
                             n=len(df),symbols=df.symbol.nunique(),dates=dates))
    return pd.DataFrame(rows)


def subgroups(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive subsets, never used to tune or choose a model."""
    enough = df.groupby("symbol").end.transform("nunique")>=10
    vendor = df.clock.eq("vendor_assumed_lag")
    subsets = {"all":df, "10plus_expiries":df[enough], "under10_expiries":df[~enough],
               "official":df[~vendor], "vendor":df[vendor]}
    subsets.update({"term_"+str(k):v for k,v in df.groupby("band")})
    columns = [m+"_"+metric for m in MODELS for metric in ("crps","brier")]
    return pd.DataFrame([
        dict(scope=k, symbols=g.symbol.nunique(), test_n=len(g), dates=g.end.nunique(),
             **g.groupby("symbol")[columns].mean().mean().to_dict()) for k,g in subsets.items()
    ])


def main() -> None:
    WORK.mkdir(exist_ok=True,parents=True)
    books = pd.read_parquet(ref.WORK/"books.parquet")
    if set(books.symbol)!=set(ROOTS) or len(set(ROOTS))!=46 or books.max_age.max()>120:
        raise ValueError("check quote coverage or age")
    data = ref.build(books)
    data = data[(data.ready>0)&(data.feature_day>0)]
    params = tune(data)
    pairs = run(data,params)
    pairs.to_csv(WORK/"pairs.csv",index=False,encoding="utf-8-sig")
    table = summary(pairs)
    table.to_csv(OUT/"hierarchy_summary.csv",index=False,encoding="utf-8-sig")
    compare = comparisons(pairs)
    compare.to_csv(OUT/"hierarchy_comparisons.csv",index=False,encoding="utf-8-sig")
    subgroups(pairs).to_csv(OUT/"hierarchy_subgroups.csv",index=False,encoding="utf-8-sig")
    print(compare.to_string(index=False))
    print("rows, forecast dates, training vintages:",len(pairs),pairs.day.nunique(),pairs.market_last_ready.nunique())


if __name__=="__main__":
    main()
