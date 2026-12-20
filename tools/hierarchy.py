"""Partially pooled slopes on the existing book-implied offset, fitted as of each vintage."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from model.factors import DELTA_CLIP, SECTOR, SECTORS, Z_CLIP

ROOTS = tuple(SECTOR)
PARENT = np.array([i for i,group in enumerate(SECTORS.values()) for _ in group.split()])
MARKET_L2 = 100.
# Selected with labels available by 2024-12-25, before the 2025 evaluation.
SECTOR_L2 = 1600.
PRODUCT_L2 = 1600.


def _check_ids(ids: np.ndarray, n: int) -> None:
    if (ids.shape!=(n,) or ids.dtype.kind not in "iu"
            or (ids<0).any() or (ids>=len(ROOTS)).any()):
        raise ValueError("unknown or misaligned product index")


def _reduce_blocks(blocks: np.ndarray, penalty: float) -> tuple[np.ndarray,np.ndarray]:
    """Eliminate a child slope block, carrying its quadratic loss up to its parent."""
    size = blocks.shape[-2]
    h = blocks[:,:,:size] + penalty*np.eye(size)
    response = np.linalg.solve(h,blocks)
    return penalty*response, response


def _expand(parent: np.ndarray, response: np.ndarray) -> np.ndarray:
    return response[:,:,-1] - np.einsum("ijk,ik->ij",response[:,:,:-1],parent)


@dataclass(frozen=True)
class Slopes:
    market: np.ndarray
    sector: np.ndarray
    product: np.ndarray

    def combined(self) -> np.ndarray:
        return self.market + self.sector[PARENT] + self.product

    def delta(self, z: np.ndarray, ids: np.ndarray) -> np.ndarray:
        _check_ids(ids,len(z))
        return np.einsum("ij,ij->i",z,self.combined()[ids]).clip(-DELTA_CLIP, DELTA_CLIP)


class Training:
    """Inputs and standardization are local to one historical information set."""

    def __init__(self, x: np.ndarray, ids: np.ndarray, offset: np.ndarray, y: np.ndarray) -> None:
        _check_ids(ids,len(x))
        if offset.shape!=ids.shape or y.shape!=ids.shape:
            raise ValueError("misaligned targets")
        valid = np.isfinite(x)
        counts = valid.sum(axis=0)
        self.mean = np.where(valid,x,0.).sum(axis=0)/np.maximum(counts,1)
        centered = np.where(valid,x-self.mean,0.)
        scale = np.sqrt((centered**2).sum(axis=0)/np.maximum(counts,1))
        self.scale = np.where((counts>=2)&(scale>1e-10),scale,np.inf)
        self.z = self.transform(x)
        self.ids, self.offset, self.y = ids, offset, y
        self.groups = [(k,np.flatnonzero(ids==k)) for k in np.unique(ids)]
        if not len(ids) or not np.isfinite(offset).all() or not np.isin(y,[0,1]).all():
            raise ValueError("invalid training data")

    def transform(self, x: np.ndarray) -> np.ndarray:
        return np.nan_to_num((x-self.mean)/self.scale).clip(-Z_CLIP, Z_CLIP)

    def fit(self) -> Slopes:
        """Joint Newton updates with market, sector and product penalties."""
        n, k = len(ROOTS), self.z.shape[1]
        b = np.zeros((n,k))
        for _ in range(40):
            eta = np.einsum("ij,ij->i",self.z,b[self.ids])
            p = expit(self.offset+eta)
            w = p*(1.-p)
            rhs = w*eta+(self.y-p)
            # Block i contains the normal equations [Z'WZ | Z'(W*eta + y - p)].
            blocks = np.zeros((n,k,k+1))
            for j,rows in self.groups:
                z = self.z[rows]
                blocks[j,:,:k] = (z.T*w[rows])@z
                blocks[j,:,k] = z.T@rhs[rows]
            blocks, prod_map = _reduce_blocks(blocks,PRODUCT_L2)
            groups = np.zeros((len(SECTORS),k,k+1))
            np.add.at(groups,PARENT,blocks)
            groups, sector_map = _reduce_blocks(groups,SECTOR_L2)
            full = groups.sum(axis=0)
            market = np.linalg.solve(full[:,:k]+MARKET_L2*np.eye(k),full[:,-1])
            sector = _expand(np.broadcast_to(market,(len(SECTORS),k)),sector_map)
            product = _expand(market+sector[PARENT],prod_map)
            slopes = Slopes(market,sector,product)
            next_b = slopes.combined()
            if np.max(np.abs(next_b-b))<1e-10:
                return slopes
            b = next_b
        raise ArithmeticError("hierarchical logit did not converge")
