"""Daily inputs and same-session market ranks shared by fitting and inference."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re
from typing import Mapping, Sequence

import numpy as np
from scipy.stats import rankdata

NAMES = (
    "carry", "basis_mom_20", "basis_mom_60", "tsmom_5", "tsmom_20", "tsmom_60",
    "dist_52w_high", "close_settle_gap", "good_bad_rv_diff", "oi_chg_20", "vol_oi_ratio",
    "carry_vol", "tsmom_5_vol", "tsmom_20_vol", "tsmom_60_vol", "curve_curv",
    "front_oi_share", "oi_term_slope", "vol_ratio", "volume_shift", "down_share", "range_pos",
    "cs_carry_rank", "cs_basis_mom_60_rank", "cs_dist_52w_rank", "carry_roll_yield",
    "log_h", "is_short",
)
MARKET = NAMES[22:-2]
History = Mapping[str, Sequence[Mapping[str, str | float]]]
MAX_GAP = 12


@dataclass(frozen=True)
class Panel:
    codes: tuple[str, ...]
    day: np.ndarray
    ordinal: np.ndarray
    month: np.ndarray
    close: np.ndarray
    high: np.ndarray
    low: np.ndarray
    settle: np.ndarray
    volume: np.ndarray
    interest: np.ndarray
    good: np.ndarray
    ready: np.ndarray


def make_panel(symbol: str, history: History, cutoff: int) -> Panel:
    """Keep the union of this root's session dates, including invalid bars."""
    if not re.fullmatch("[A-Z]{1,3}", symbol) or not history:
        raise ValueError("expected one symbol and its dated contracts")
    codes = tuple(sorted(history))
    days: set[int] = set()
    entries: list[tuple[int,int,tuple[float,...]]] = []
    months = []
    for j,code in enumerate(codes):
        if not re.fullmatch(symbol + r"[0-9]{2}(?:0[1-9]|1[0-2])",code):
            raise ValueError("mixed symbol or invalid maturity: "+code)
        months.append(12*int(code[-4:-2])+int(code[-2:]))
        seen: set[int] = set()
        for bar in history[code]:
            day = int(str(bar["d"]).replace("-", ""))
            if day > cutoff:
                continue
            if day in seen:
                raise ValueError("duplicate contract date")
            seen.add(day)
            days.add(day)
            entries.append((day,j,tuple(float(bar[k]) for k in "ohlcvps")))
    if not days:
        raise ValueError("no bars before cutoff")
    dates = np.array(sorted(days), dtype=int)
    ordinal = np.array([date.fromisoformat(str(x)).toordinal() for x in dates])
    slots = {v:i for i,v in enumerate(dates)}
    a = np.full((len(dates),len(codes),7),np.nan)
    for day,j,row in entries:
        a[slots[day],j] = row
    op,hi,lo,close,vol,oi,settle = np.moveaxis(a,2,0)
    good = (np.isfinite(a[:,:,:6]).all(axis=2) & (lo>0) & (lo<=op) & (op<=hi)
            & (lo<=close) & (close<=hi) & (vol>0) & (oi>=0))
    # A 20-return window cannot jump over a missing session, halt or long calendar gap.
    ready = np.zeros_like(good)
    count = np.vstack([np.zeros(len(codes)),np.cumsum(good,axis=0)])
    if len(dates)>=21:
        gaps = np.r_[0,np.cumsum(np.diff(ordinal)>MAX_GAP)]
        ready[20:] = (count[21:]-count[:-21]==21) & (gaps[20:]==gaps[:-20])[:,None]
    return Panel(codes, dates, ordinal, np.array(months), close, hi, lo, settle, vol, oi, good, ready)


def feature_matrix(p: Panel, i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows use data through i inclusive, for contract j. Missing columns remain NaN."""
    if np.any(i<20) or not p.ready[i,j].all() or np.any(p.interest[i,j]<=0):
        raise ValueError("a continuous 21-session window and positive open interest are required")
    n = len(i)
    x = np.full((n,len(NAMES)-2),np.nan)
    index = i[:,None]-np.arange(20,-1,-1)
    prices = p.close[index,j[:,None]]
    returns = np.diff(np.log(prices),axis=1)
    sq = returns**2
    rv = np.sqrt(np.mean(sq,axis=1))
    variance = sq.sum(axis=1)
    front = p.close[i,j]
    interest = p.interest[i,j]
    volume = p.volume[i,j]
    after = p.good[i] & (p.interest[i]>0) & (p.month[None,:]>p.month[j,None])
    after_order = np.cumsum(after,axis=1)
    near = np.argmax(after,axis=1)
    far = np.argmax(after & (after_order==2),axis=1)
    has_next = after.any(axis=1)
    has_far = after.sum(axis=1)>=2
    with np.errstate(invalid="ignore",divide="ignore"):
        spread = np.log(front / p.close[i,near])
        x[:,0] = np.where(has_next,spread*12/(p.month[near]-p.month[j]),np.nan)
        for k,span in enumerate((20,60)):
            old = np.maximum(0,i-span)
            valid = has_next & (i>=span) & p.good[old,near] & p.good[old,j]
            x[valid,1+k] = (spread-np.log(p.close[old,j]/p.close[old,near]))[valid]
        x[:,3:5] = np.log(front[:,None]/prices[:,[15,0]])
        old = np.maximum(0,i-60)
        count = np.vstack([np.zeros(len(p.codes)),np.cumsum(p.good,axis=0)])
        valid = (i>=60) & (count[i+1,j]-count[old,j]==61) & (p.ordinal[i]-p.ordinal[old]<=110)
        x[valid,5] = np.log(front/p.close[old,j])[valid]
        # Use this product's most active contract on each historical day, not a future roll map.
        lead = np.argmax(np.where(p.good,p.volume,-1.),axis=1)
        high = np.where(p.good.any(axis=1),p.high[np.arange(len(lead)),lead],np.nan)
        k = i>=251
        if k.any():
            windows = np.lib.stride_tricks.sliding_window_view(high,252)
            x[k,6] = front[k]/np.max(windows[i[k]-251],axis=1)-1
        x[:,7] = np.where(p.settle[i,j]>0,front/p.settle[i,j]-1,np.nan)
        x[:,8] = (np.sign(returns)*sq).sum(axis=1)/variance
        x[:,9] = np.log(interest/p.interest[i-20,j])
        x[:,10] = volume/interest
        x[:,11:15] = x[:,[0,3,4,5]]/rv[:,None]
        second = np.log(p.close[i,near]/p.close[i,far])*12/(p.month[far]-p.month[near])
        x[:,15] = np.where(has_far,x[:,0]-second,np.nan)
        x[:,16] = interest/np.where(p.good[i],p.interest[i],0.).sum(axis=1)
        x[:,17] = np.where(has_next,np.log(p.interest[i,near]/interest),np.nan)
        x[:,18] = np.sqrt(sq[:,-5:].mean(axis=1))/rv
        vol20 = p.volume[index[:,1:],j[:,None]]
        x[:,19] = np.tanh(np.log2(vol20[:,-5:].mean(axis=1)/vol20[:,:15].mean(axis=1)))
        x[:,20] = 2.*np.where(returns<0,sq,0.).sum(axis=1)/variance-1.
        low = prices[:,1:].min(axis=1)
        x[:,21] = 2.*(front-low)/(prices[:,1:].max(axis=1)-low)-1.
    x[:,25] = front_roll(p,i)
    x[~np.isfinite(x)] = np.nan
    return x,rv


def front_roll(p: Panel, i: np.ndarray) -> np.ndarray:
    liquid = p.good[i] & (p.interest[i]>0)
    both = liquid.sum(axis=1)>=2
    out = np.full(len(i),np.nan)
    if both.any():
        a,b = np.argsort(np.where(liquid[both],p.month,np.inf),axis=1)[:,:2].T
        t = i[both]
        out[both] = 12*np.log(p.close[t,a]/p.close[t,b])/(p.month[b]-p.month[a])
    return out


def market_inputs(p: Panel, dates: np.ndarray) -> np.ndarray:
    """One volume leader per root per exact session; never forward fill."""
    out = np.full((len(dates),3),np.nan)
    i = p.day.searchsorted(dates).clip(max=len(p.day)-1)
    eligible = p.ready[i] & (p.interest[i]>0)
    use = eligible.any(axis=1) & (p.day[i]==dates)
    if use.any():
        lead = np.where(eligible[use],p.volume[i[use]],-1).argmax(axis=1)
        x,_ = feature_matrix(p,i[use],lead)
        out[use] = x[:,[0,2,6]]
    return out


def market_ranks(values: np.ndarray) -> np.ndarray:
    """Rank across roots (axis zero), using average ties and neutral missing z-scores."""
    count = np.isfinite(values).sum(axis=0)
    return (rankdata(values,axis=0,nan_policy="omit")-1)/np.where(count>1,count-1,np.nan)-.5


def futures_features(symbol: str, contract: str, history: History, feature_cut: int,
                     *, peers: Mapping[str,History] | None = None) -> dict[str,float | None]:
    """Pass all available supported histories in peers to reproduce market ranks."""
    panel = make_panel(symbol,history,feature_cut)
    if date.fromisoformat(str(feature_cut)).toordinal()-panel.ordinal[-1] > MAX_GAP:
        raise ValueError("stale daily history at feature cutoff")
    j = panel.codes.index(contract)
    x,_ = feature_matrix(panel,np.array([len(panel.day)-1]),np.array([j]))
    if peers:
        from .factors import SECTOR
        if set(peers)-set(SECTOR):
            raise ValueError("unsupported peer")
        day = panel.day[-1:]
        inputs = [market_inputs(panel,day)]
        for root,bars in peers.items():
            if root != symbol and any(int(str(b["d"]).replace("-","")) <= day[0]
                                      for rows in bars.values() for b in rows):
                inputs.append(market_inputs(make_panel(root,bars,int(day[0])),day))
        x[0,22:25] = market_ranks(np.stack(inputs))[0,0]
    return {k:float(v) if np.isfinite(v) else None for k,v in zip(NAMES[:-2],x[0],strict=True)}
