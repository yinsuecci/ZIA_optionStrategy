"""Price commodity and BTC option snapshots from a JSON file or a JSONL stream."""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
import csv
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from typing import Any, TextIO

from .engine import predict_distribution


_META_FIELDS = ("future", "symbol", "asof", "expiry", "measure", "model", "forward", "discount")
_VALUATION_FIELDS = (
    "side", "strike", "bid", "ask", "mid", "spread_pct", "model_fair_value",
    "expected_payoff", "itm_prob", "edge_vs_mid", "buy_edge", "sell_edge", "signal",
)


def _csv_cell(value: Any) -> Any:
    # Quoting a CSV field alone does not keep spreadsheets from interpreting formulas.
    if isinstance(value, str):
        text = value.lstrip().lstrip("\ufeff").lstrip()
        if value.startswith(("\t", "\r", "\n")) or text.startswith(("=", "+", "-", "@", "\uff1d", "\uff0b", "\uff0d", "\uff20")):
            return "'" + value
    return value


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON field")
    return fields


def _invalid_constant(_: str) -> None:
    raise ValueError("expected finite JSON numbers")


def _valuation_rows(result: dict[str, Any]) -> Iterator[list[Any]]:
    metadata = [_csv_cell(result["metadata"][key]) for key in _META_FIELDS]
    for row in result["option_valuation"]:
        yield metadata + [_csv_cell(row[key]) for key in _VALUATION_FIELDS]


def _write_grid_csv(result: dict[str, Any], fh: TextIO) -> None:
    grid = result["grid"]
    writer = csv.writer(fh)
    writer.writerow(["bin_index", "price_lo", "price_hi", "bin_mid", "bin_prob", "cdf_hi", "pdf_bin"])
    price = grid["price"]
    cdf = grid["cdf"]
    bmid = grid["bin_mid"]
    bprob = grid["bin_prob"]
    for i in range(len(bmid)):
        dx = price[i + 1] - price[i]
        writer.writerow([i, price[i], price[i + 1], bmid[i], bprob[i], cdf[i + 1], bprob[i] / dx])


def _validate_paths(source: Path, targets: list[Path]) -> None:
    seen = [source.resolve()]
    for target in targets:
        resolved = target.resolve()
        for other in seen:
            if resolved == other or (resolved.exists() and other.exists() and resolved.samefile(other)):
                raise ValueError("input and output files must all be distinct")
            if resolved in other.parents or other in resolved.parents:
                raise ValueError("a file path cannot also be an output directory")
        if resolved.exists() and not resolved.is_file():
            raise ValueError("output must be a regular file")
        seen.append(resolved)


@contextmanager
def _staged_outputs(targets: list[Path]) -> Iterator[dict[Path, TextIO]]:
    staged: dict[Path, TextIO] = {}
    with ExitStack() as cleanup:
        with ExitStack() as handles:
            for path in targets:
                path.parent.mkdir(parents=True, exist_ok=True)
                # Same-volume staging allows atomic replacement after all handles close on Windows.
                handle = handles.enter_context(NamedTemporaryFile(
                    mode="w", encoding="utf-8", newline="", dir=path.parent,
                    prefix=".zia-cli-", suffix=".tmp", delete=False,
                ))
                cleanup.callback(Path(handle.name).unlink, missing_ok=True)
                staged[path] = handle
            yield staged
        for target, handle in staged.items():
            Path(handle.name).replace(target)


def _error_message(exc: Exception) -> str:
    if isinstance(exc, UnicodeError):
        return "invalid text encoding; use UTF-8"
    if isinstance(exc, json.JSONDecodeError):
        return f"invalid JSON at line {exc.lineno}, column {exc.colno}"
    if isinstance(exc, OSError):
        return f"{type(exc).__name__}: {exc.strerror or 'file operation failed'}"
    if isinstance(exc, KeyError):
        return f"missing required field {exc}"
    if isinstance(exc, (ValueError, ArithmeticError)):
        # The engine appends invalid user-supplied values after the diagnostic.
        return str(exc).partition(": ")[0]
    if isinstance(exc, (TypeError, AttributeError, IndexError)):
        return "invalid snapshot structure or field type"
    return f"processing failed ({type(exc).__name__})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Terminal Expiry Distribution Model CLI (Delivery v1.0)")
    parser.add_argument("input_path", type=Path, help="Input JSON (single) or JSONL (with --batch)")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output JSON/JSONL file path (default: stdout)")
    parser.add_argument("--batch", action="store_true", help="Treat input_path as newline-delimited JSONL")
    parser.add_argument("--export-valuation-csv", type=Path, default=None, help="Export option_valuation table as CSV for optimizer")
    parser.add_argument("--export-grid-csv", type=Path, default=None, help="Export discrete bin grid as CSV (single-record mode)")
    args = parser.parse_args(argv)
    if args.batch and args.export_grid_csv:
        parser.error("--export-grid-csv is only supported in single-record mode")

    targets = [path for path in (args.output, args.export_valuation_csv, args.export_grid_csv) if path]
    context = ""
    try:
        _validate_paths(args.input_path, targets)
        with args.input_path.open(encoding="utf-8-sig") as source, _staged_outputs(targets) as outputs:
            output = outputs[args.output] if args.output else sys.stdout
            valuation = csv.writer(outputs[args.export_valuation_csv]) if args.export_valuation_csv else None
            if valuation:
                valuation.writerow(_META_FIELDS + _VALUATION_FIELDS)
            records = source if args.batch else (source.read(),)
            for line_no, record in enumerate(records, 1):
                if args.batch and not record.strip():
                    continue
                context = f"batch line {line_no}: " if args.batch else ""
                snapshot = json.loads(record, object_pairs_hook=_unique_fields, parse_constant=_invalid_constant)
                if not isinstance(snapshot, dict):
                    raise ValueError("expected a JSON object")
                result = predict_distribution(snapshot)
                payload = json.dumps(result, ensure_ascii=args.batch, indent=None if args.batch else 2, allow_nan=False)
                output.write(payload + "\n")
                if valuation:
                    valuation.writerows(_valuation_rows(result))
                if args.export_grid_csv:
                    _write_grid_csv(result, outputs[args.export_grid_csv])
                context = ""
    except Exception as exc:
        parser.error(context + _error_message(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
