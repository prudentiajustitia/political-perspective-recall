"""A data/CSV discrepancy must fail the verification command."""

import csv
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_verification_fails_when_saved_coverage_disagrees(tmp_path):
    for directory in ("data", "config"):
        shutil.copytree(ROOT / directory, tmp_path / directory)
    shutil.copytree(ROOT / "results/agg", tmp_path / "results/agg")
    path = tmp_path / "results/agg/coverage_topic.csv"
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        columns, rows = reader.fieldnames, list(reader)
    rows[0]["coverage_sum"] = str(float(rows[0]["coverage_sum"]) + 0.125)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    result = subprocess.run(
        [sys.executable, str(ROOT / "verify/reverify.py"), "--root", str(tmp_path),
         "--out", str(tmp_path / "verification")],
        capture_output=True, text=True, check=False,
    )
    assert "FAIL" in result.stdout, result.stdout
    assert result.returncode == 1, result.stdout[-3000:] + result.stderr
