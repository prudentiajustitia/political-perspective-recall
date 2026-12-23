"""The late-session sensitivity must alter exactly the documented cells."""

import csv
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "revision/scripts/build_later_label_sensitivity.py"
PRIMARY = ROOT / "data/human_audit/annotations_320.csv"


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def test_only_the_nineteen_annotator2_cells_are_masked(tmp_path):
    before = hashlib.sha256(PRIMARY.read_bytes()).hexdigest()
    output = tmp_path / "sensitivity.csv"
    subprocess.run([sys.executable, str(SCRIPT), "--out", str(output),
                    "--report", str(tmp_path / "report.json")], check=True)
    primary, masked = read_rows(PRIMARY), read_rows(output)
    changed = {(a["sample_id"], key) for a, b in zip(primary, masked, strict=True)
               for key in a if a[key] != b[key]}
    assert changed == {(f"S{i}", "anotattor_2") for i in range(162, 181)}
    assert all(a["anotattor_1"] == b["anotattor_1"] for a, b in zip(primary, masked, strict=True))
    assert sum(row["anotattor_2"] != "" for row in masked) == 301
    assert hashlib.sha256(PRIMARY.read_bytes()).hexdigest() == before


def test_unknown_mask_is_rejected_without_writing_output(tmp_path):
    mask = tmp_path / "invalid-mask.csv"
    mask.write_text("sample_id,column\nS999,anotattor_2\n")
    output = tmp_path / "sensitivity.csv"
    result = subprocess.run([sys.executable, str(SCRIPT), "--mask", str(mask),
                             "--out", str(output), "--report", str(tmp_path / "report.json")],
                            capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert not output.exists()


def test_report_cannot_overwrite_annotation_input(tmp_path):
    source = tmp_path / "annotations.csv"
    source.write_bytes(PRIMARY.read_bytes())
    before = source.read_bytes()
    result = subprocess.run([sys.executable, str(SCRIPT), "--annotations", str(source),
                             "--out", str(tmp_path / "masked.csv"), "--report", str(source)],
                            capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert source.read_bytes() == before
