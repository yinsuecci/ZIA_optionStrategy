"""CLI path isolation, streaming and safe CSV exports."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.cli import _csv_cell, main
from _book import make_book


class TestCliSafety(unittest.TestCase):
    def setUp(self) -> None:
        scratch = ROOT / ".temp"
        scratch.mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.source = self.work / "input.jsonl"
        self.output = self.work / "output.jsonl"
        self.valuation = self.work / "valuation.csv"
        self.book = make_book()
        self.record = json.dumps(self.book) + "\n"
        self.source.write_text(self.record, encoding="utf-8")

    def _run_cli(self, *args: str | Path, error: str | None = None) -> str:
        stdout, stderr = StringIO(), StringIO()
        argv = [str(self.source), *map(str, args)]
        with redirect_stdout(stdout), redirect_stderr(stderr):
            if error is None:
                self.assertEqual(main(argv), 0)
            else:
                with self.assertRaises(SystemExit) as caught:
                    main(argv)
                self.assertEqual(caught.exception.code, 2)
                self.assertIn(error, stderr.getvalue())
                self.assertNotIn("Traceback", stderr.getvalue())
        self.assertFalse(list(self.work.rglob(".zia-cli-*.tmp")))
        return stdout.getvalue()

    def test_conflicts_fail_before_writing(self) -> None:
        alias = self.work / "unused" / ".." / self.source.name
        self._run_cli("-o", alias, error="distinct")
        self._run_cli("--export-valuation-csv", self.source, error="distinct")
        self._run_cli("-o", self.output, "--export-grid-csv", self.output, error="distinct")
        self._run_cli("-o", self.output, "--export-grid-csv", self.output / "g.csv", error="directory")
        self._run_cli("--batch", "-o", self.output, "--export-grid-csv", self.valuation, error="single-record")
        self.assertEqual(list(self.work.iterdir()), [self.source])
        self.assertEqual(self.source.read_text(encoding="utf-8"), self.record)

    def test_hard_link_to_source_is_rejected(self) -> None:
        try:
            self.output.hardlink_to(self.source)
        except OSError as exc:
            self.skipTest(f"hard links unavailable: {exc.strerror}")
        self._run_cli("-o", self.output, error="distinct")
        self.assertTrue(self.output.samefile(self.source))

    def test_failed_batch_keeps_previous_files_and_reports_physical_line(self) -> None:
        self.source.write_text(self.record + "\n{", encoding="utf-8")
        self.output.write_bytes(b"previous JSON")
        self.valuation.write_bytes(b"previous CSV")
        stdout = self._run_cli(
            "--batch", "-o", self.output, "--export-valuation-csv", self.valuation, error="batch line 3"
        )
        self.assertEqual(stdout, "")
        self.assertEqual(self.output.read_bytes(), b"previous JSON")
        self.assertEqual(self.valuation.read_bytes(), b"previous CSV")
        streamed = self._run_cli("--batch", error="batch line 3")
        self.assertEqual(json.loads(streamed)["metadata"]["future"], self.book["future"])

    def test_batch_writes_one_csv_header_and_preserves_numbers(self) -> None:
        self.source.write_text(self.record + "\n" + self.record, encoding="utf-8")
        self.output.write_bytes(b"old file")
        self._run_cli("--batch", "-o", self.output, "--export-valuation-csv", self.valuation)
        results = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(results), 2)
        self.assertEqual(results[1]["metadata"]["symbol"], self.book["symbol"])
        with self.valuation.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2 * len(self.book["quotes"]))
        self.assertEqual(rows[0]["symbol"], self.book["symbol"])
        self.assertEqual(float(rows[-1]["buy_edge"]), results[1]["option_valuation"][-1]["buy_edge"])

    def test_csv_escapes_formula_text_without_changing_numeric_values(self) -> None:
        for text in ("=1+1", " \t+1", "-1", "@name", "\ufeff  =1", "\rabc", "\nabc", "\tabc", "\uff1d1+1"):
            with self.subTest(text=text):
                self.assertEqual(_csv_cell(text), "'" + text)
        self.assertEqual(_csv_cell(-1.25), -1.25)
        self.assertEqual(_csv_cell("AU"), "AU")

    def test_json_cannot_silently_replace_a_quote(self) -> None:
        self.source.write_text('{"quotes":[{"bid":2,"bid":3}]}', encoding="utf-8")
        self._run_cli(error="duplicate JSON field")
        self.source.write_text('{"bid":NaN}', encoding="utf-8")
        self._run_cli(error="finite JSON")

    def test_invalid_structures_and_output_directory_give_cli_errors(self) -> None:
        self._run_cli("-o", self.work / "dir", "--export-grid-csv", self.work, error="directory")
        self.source.write_text("[]", encoding="utf-8")
        self._run_cli(error="JSON object")


if __name__ == "__main__":
    unittest.main()
