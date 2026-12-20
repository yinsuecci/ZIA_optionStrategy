"""Rebuild 14:55 option books from the archived tick reductions and solve the base laws."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "statistics/option_ticks"
DEST = ROOT / ".private/tick_fit/books.parquet"
ZONE = timezone(timedelta(hours=8))
KEY = ["symbol", "future", "day", "end"]
FIELDS = ["a1_p", "b1_p", "a1_v", "b1_v"]
WORKERS = min(6, os.cpu_count() or 1)

# Each worker solves many small systems. Nested BLAS threads slow these down.
if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from model.engine import _parse_and_solve_base

Quote = tuple[str, float, float, float, float]
Task = tuple[dict[str, Any], list[Quote]]


def _read(job: tuple[Path, list[int]]) -> pd.DataFrame:
    path, days = job
    x = pd.read_parquet(path, columns=["day", "time", "contract_code", *FIELDS],
                        filters=[("day", "in", days)], use_threads=False)
    x = x[x.time.mod(1_000_000).between(145300, 145500)].copy()
    x["source"] = path.stem
    return x


def extract(source: Path, anchors: pd.DataFrame, counts: Counter[str]) -> pd.DataFrame:
    """Match contracts by inventory member, not by the option code alone."""
    if anchors.duplicated(KEY).any() or not anchors.day.lt(anchors.end).all():
        raise ValueError("duplicate or expired anchor")
    keys = anchors[KEY].assign(month=anchors.day // 100, issue=np.arange(len(anchors)))
    meta = pd.read_parquet(source / "book_coordinate_audit.parquet")
    meta = meta[meta.status.eq("matched") & meta.exchange.ne("CCFX")].copy()
    meta["end"] = meta.expiration.dt.strftime("%Y%m%d").astype(int)
    match = ["future", "end", "month"]
    menu = keys[["symbol", *match]].drop_duplicates()
    meta = meta.merge(menu, on=match, validate="m:1")
    lookup = meta[["source", "contract_code", "symbol", "future", "end", "side", "strike"]].drop_duplicates()
    dates = meta[["source", *match]].drop_duplicates().merge(keys, on=match)
    inventory = pd.read_csv(source / "archive_inventory.csv", usecols=["key", "csv"])
    sources = dates.groupby("source").day.unique()
    if not sources.index.isin(inventory.loc[inventory.csv, "key"]).all():
        raise ValueError("unidentified tick archive member")
    jobs = [(source / "books" / f"{k}.parquet", days.tolist()) for k, days in sources.items()]
    counts["archives_used"] = len(jobs)
    with ThreadPoolExecutor(max_workers=4) as pool:
        tape = pd.concat(pool.map(_read, jobs), ignore_index=True)
    legs = tape.merge(lookup, on=["source", "contract_code"], validate="m:1")
    legs = legs.merge(keys[KEY + ["issue"]], on=KEY, validate="m:1")
    order = ["issue", "side", "strike"]
    legs = legs.sort_values("time", kind="stable").drop_duplicates(order, keep="last")
    if not (legs.time // 1_000_000).eq(legs.day).all() or not legs.side.isin(["CALL", "PUT"]).all():
        raise ValueError("inconsistent tick date or option side")
    spread = 2 * (legs.a1_p - legs.b1_p) / (legs.a1_p + legs.b1_p)
    clean = (np.isfinite(legs[FIELDS]).all(axis=1) & legs.b1_p.gt(0) & legs.a1_p.ge(legs.b1_p)
             & legs.b1_v.gt(0) & legs.a1_v.gt(0) & legs.strike.gt(0) & spread.le(.25))
    counts["invalid_or_wide_legs"] = int((~clean).sum())
    legs = legs.loc[clean].sort_values(order).copy()
    t = legs.time.mod(1_000_000)
    legs["second"] = t // 10000 * 3600 + t // 100 % 100 * 60 + t % 100
    counts["clean_legs_at_145500"] = len(legs)
    return legs


def prepare(anchors: pd.DataFrame, legs: pd.DataFrame, counts: Counter[str]) -> list[Task]:
    # Check the archived ATM pair before enforcing the extra millisecond of latency.
    atm = legs[legs.strike.eq(legs.issue.map(anchors.strike))]
    for side, columns in (("CALL", ["cb", "ca", "call_time"]), ("PUT", ["pb", "pa", "put_time"])):
        got = atm[atm.side.eq(side)].set_index("issue").reindex(anchors.index)
        if not np.array_equal(got[["b1_p", "a1_p", "second"]].to_numpy(), anchors[columns].to_numpy()):
            raise ValueError(f"archived {side} anchor disagrees with source tick prices or time")
    stale = (53700.001 - legs.second).gt(120)
    rejected = set(atm.loc[stale.loc[atm.index], "issue"])
    counts["stale_legs"] = int(stale.sum())
    counts["stale_anchor_issues"] = len(rejected)
    kept = legs[~stale & ~legs.issue.isin(rejected)]
    counts["submitted_legs"] = len(kept)
    fields = ["symbol", "future", "day", "end", "band", "sessions", "rate_source", "discount", "F", "sd"]
    rows = anchors[fields].to_dict("records")
    cols = ["side", "strike", "b1_p", "a1_p", "second"]
    tasks = [(dict(rows[i], issue=i), list(g[cols].itertuples(index=False, name=None)))
             for i, g in kept.groupby("issue", sort=True)]
    if len(tasks) + len(rejected) != len(anchors):
        raise ValueError("unaccounted anchor after filtering")
    return tasks


def _solve(task: Task) -> dict[str, Any]:
    row, legs = task
    day = datetime.strptime(str(row["day"]), "%Y%m%d").replace(tzinfo=ZONE)
    end = datetime.strptime(str(row["end"]), "%Y%m%d").replace(hour=15, tzinfo=ZONE)
    cutoff = day.replace(hour=14, minute=55)
    asof = cutoff + timedelta(milliseconds=1)
    rate_day = datetime.fromisoformat(str(row["rate_source"])).date()
    if rate_day >= day.date():
        raise ValueError("rate is not prior to issue day")
    quotes = [dict(side=side[0], strike=k, bid=b, ask=a, known_at=(day + timedelta(seconds=t)).isoformat())
              for side, k, b, a, t in legs]
    book = dict(symbol=row["symbol"], future=row["future"].upper(), term=row["band"], sessions=row["sessions"],
                forward=row["F"], sd=row["sd"], discount=row["discount"], known_at=cutoff.isoformat(),
                rate_known_at=f"{rate_day}T23:59:59+08:00", asof=asof.isoformat(), expiry=end.isoformat(),
                quotes=quotes)
    try:
        price, cdf, f, _, _, _, audit = _parse_and_solve_base(book)
    except ArithmeticError as exc:
        return dict(issue=row["issue"], failure=str(exc))
    up = float(1 - np.interp(f, price, cdf))
    if not 0 < up < 1:
        return dict(issue=row["issue"], failure="degenerate forward probability")
    return dict(issue=row["issue"], price=price, cdf=cdf, q_up=up, n_legs=len(legs),
                max_age=53700.001 - min(q[-1] for q in legs), duality_gap=audit["duality_gap"])


def main() -> None:
    anchors = pd.read_parquet(SOURCE / "anchors.parquet").reset_index(drop=True)
    counts: Counter[str] = Counter(anchors=len(anchors))
    legs = extract(SOURCE, anchors, counts)
    tasks = prepare(anchors, legs, counts)
    print(json.dumps(counts), flush=True)
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for result in pool.map(_solve, tasks, chunksize=16):
            (failures if "failure" in result else rows).append(result)
    counts["solver_failures"] = len(failures)
    counts["solved"] = len(rows)
    out = anchors.join(pd.DataFrame(rows).set_index("issue"), how="inner", validate="1:1")
    if set(out.symbol) != set(anchors.symbol) or len(out) != len(rows):
        raise ValueError("lost a product or solved issue")
    counts["symbols"] = out.symbol.nunique()
    counts["solved_legs"] = int(out.n_legs.sum())
    table = pa.Table.from_pandas(out, preserve_index=False)
    audit = json.dumps(dict(counts=counts, failures=failures), allow_nan=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), b"tick_audit": audit.encode()})
    DEST.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, DEST, compression="zstd", use_dictionary=False)
    print(audit, flush=True)


if __name__ == "__main__":
    main()
