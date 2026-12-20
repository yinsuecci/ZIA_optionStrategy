"""As-of feature matrices. Cross-product ranks are for the archived comparator only."""
from __future__ import annotations

from datetime import date
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from model.daily import NAMES, MAX_GAP, feature_matrix, make_panel

ROOT = Path(__file__).resolve().parents[1]
BARS = ROOT / "statistics/option_ticks/physical_research/contract_bars"
KEY = ["symbol","future","day","end"]
RANK = [0, 2, 6]


def one_product(g: pd.DataFrame, cutoff: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    symbol = g.symbol.iat[0]
    if g.symbol.nunique()!=1:
        raise ValueError("expected one product")
    history = {}
    contracts = {}
    for src in sorted(BARS.glob("*_"+symbol+"[0-9][0-9][0-9][0-9].json.gz")):
        with gzip.open(src,"rt",encoding="utf-8") as f:
            item = json.load(f)
        code = item["code"].upper()
        if code[:-4]!=symbol or code in history:
            raise ValueError(f"unexpected contract: {code}")
        history[code] = item["bars"]
        contracts[item["future"].upper()] = code
    panel = make_panel(symbol,history,cutoff)
    live = panel.ready & (panel.interest>0)
    j = g.future.str.upper().map(contracts).map({name:j for j,name in enumerate(panel.codes)})
    i = panel.day.searchsorted(g.day.to_numpy(), side="left")-1
    jj = j.fillna(0).to_numpy(dtype=int)
    days = np.array([date.fromisoformat(str(d)).toordinal() for d in g.day])
    valid = j.notna().to_numpy() & (i>=20) & live[i,jj] & (days-panel.ordinal[i]<=MAX_GAP+1)
    k = np.flatnonzero(valid)
    x = np.full((len(g),len(NAMES)), np.nan)
    x[k,:-2],_ = feature_matrix(panel,i[k],jj[k])
    x[:, -2] = np.log(g.sessions)
    x[:, -1] = g.band.eq("short")
    out = pd.DataFrame(x,columns=NAMES,index=g.index)
    out["feature_day"] = np.where(valid,panel.day[i],0)
    out["code"] = g.future.str.upper().map(contracts)
    # The comparator cannot use future sample membership to rank contemporaneous contracts.
    u = np.flatnonzero(live.any(axis=1))
    v = np.argmax(np.where(live[u],panel.volume[u],-1.),axis=1)
    lead,_ = feature_matrix(panel,u,v)
    ref = pd.DataFrame(lead[:,RANK],index=panel.day[u],columns=RANK)
    ref["symbol"] = symbol
    return out,ref


def build(data: pd.DataFrame) -> pd.DataFrame:
    local = []
    comparators = []
    for _,g in data.groupby("symbol"):
        features,ref = one_product(g,int(data.day.max()))
        local.append(features)
        comparators.append(ref)
    result = pd.concat(local).sort_index()
    if not result.index.equals(data.index) or not result.feature_day.lt(data.day).all():
        raise ValueError("misaligned or noncausal feature")
    for idx,col in zip(RANK,NAMES[22:25],strict=True):
        by_day = pd.concat(comparators).pivot(columns="symbol",values=idx).sort_index()
        groups = {day:np.sort(row.dropna().to_numpy()) for day,row in by_day.iterrows()}
        def position(day: int, value: float) -> float:
            peer = groups.get(day)
            if peer is None or len(peer)<2 or not np.isfinite(value):
                return np.nan
            return float((peer.searchsorted(value,"left")+peer.searchsorted(value,"right"))/len(peer)-1)
        result["legacy_"+col] = [position(d,x) for d,x in zip(result.feature_day,result[NAMES[idx]],strict=True)]
    return data.join(result,validate="1:1")
