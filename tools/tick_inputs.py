"""Build lagged features from each commodity's own contract history."""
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


def one_product(g: pd.DataFrame, cutoff: int) -> pd.DataFrame:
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
    return out


def build(data: pd.DataFrame) -> pd.DataFrame:
    cutoff = int(data.day.max())
    result = pd.concat([one_product(g, cutoff) for _,g in data.groupby("symbol")]).sort_index()
    if not result.index.equals(data.index) or not result.feature_day.lt(data.day).all():
        raise ValueError("misaligned or noncausal feature")
    return data.join(result,validate="1:1")
