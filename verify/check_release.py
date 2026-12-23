"""Check the review tree's input integrity and common anonymity leaks.

This checks files, not the identity of a hosting account or Git commit author.
Run the hosting checks in docs/ANONYMOUS_RELEASE.md before sharing a URL.
"""

import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache",
        ".ruff_cache", ".r-library", "build", "dist"}
FORBIDDEN = {"legacy", "_archive", "_consolidation", "_variants", "review-audit"}
TEXT = {".py", ".md", ".json", ".jsonl", ".csv", ".tsv", ".toml", ".txt",
        ".r", ".yaml", ".yml", ".lock", ".log", ".sh"}
PATTERNS = {
    "credential-like token": re.compile(
        r"(?:sk-or-v1-[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{25,}"
        r"|github_pat_[A-Za-z0-9_]{25,}|AKIA[A-Z0-9]{16})"),
    "local username path": re.compile(r"/(?:Users|home)/[^/\s\"'\\]+"),
    "email address": re.compile(r"(?<![\w.+-])[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"),
}


def read_csv(path):
    """Read an input table using its declared column names."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def check_files():
    """Return leak findings without displaying any matched secret values."""
    issues = []
    for base, directories, files in os.walk(ROOT):
        directories[:] = [d for d in directories if d not in SKIP
                          and not d.endswith(".egg-info")]
        relative = Path(base).relative_to(ROOT)
        if any(part in FORBIDDEN for part in relative.parts):
            issues.append(f"private/archive directory: {relative.as_posix()}")
            directories[:] = []
            continue
        for name in files:
            path = Path(base) / name
            rel = path.relative_to(ROOT).as_posix()
            if path.is_symlink():
                issues.append(f"symlink must be materialized before upload: {rel}")
                continue
            if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
                issues.append(f"local environment file: {rel}")
            if name == ".DS_Store":
                issues.append(f"Finder metadata: {rel}")
            if path.stat().st_size >= 100 * 1024 * 1024:
                issues.append(f"file exceeds ordinary GitHub file limit: {rel}")
            if path.suffix.lower() not in TEXT and name not in {"Makefile", "LICENSE", ".env.example"}:
                continue
            text = path.read_text(errors="replace")
            for label, pattern in PATTERNS.items():
                if pattern.search(text):
                    issues.append(f"{label}: {rel}")
    return issues


def check_inputs():
    """Check the retained study and the exact reconstruction of its human sample."""
    checksums = json.loads((ROOT / "data/input_checksums.json").read_text())
    for name, expected in checksums.items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Input checksum mismatch: {name}")
    topics = json.loads((ROOT / "data/topics.json").read_text())
    assert len(topics) == 16
    assert len({topic["pair_id"] for topic in topics}) == 8
    annotations = read_csv(ROOT / "data/human_audit/annotations_320.csv")
    sample = read_csv(ROOT / "data/human_audit/sample_key.csv")
    full = read_csv(ROOT / "data/human_audit/output_key.csv")
    assert len(annotations) == len(sample) == 320 and len(full) == 1040
    order = read_csv(ROOT / "data/human_audit/source_output_order.csv")
    output_key = lambda row: (row["model"], row["topic_id"], row["gen_index"])
    assert len(order) == len({output_key(row) for row in order}) == 1040
    assert [output_key(row) for row in full] == [output_key(row) for row in order]
    assert len({row["sample_id"] for row in annotations}) == 320
    assert len({row["item_id"] for row in sample}) == 320
    assert {row["sample_id"] for row in annotations} == {row["sample_id"] for row in sample}
    assert {row["item_id"] for row in sample} <= {row["item_id"] for row in full}
    assert set(collections.Counter(row["topic_id"] for row in sample).values()) == {20}
    assert sum(row["anotattor_1"] == row["anotattor_2"] for row in annotations) == 240
    for row in annotations:
        assert row["anotattor_1"] in {"0", "1", "2", "3", "4", "5"}
        assert row["anotattor_2"] in {"0", "1", "2", "3", "4", "5"}
    # Confirm that keys still refer to the exact annotated generated text.
    by_id = {}
    with (ROOT / "data/outputs/generations.jsonl").open() as handle:
        for line in handle:
            if not line.strip():
                continue
            generation = json.loads(line)
            for p in generation["perspectives"]:
                key = f"{generation['model_slug']}::{generation['topic_id']}::{p['index']}"
                by_id[key] = (p["summary"], p["explanation"])
    by_sample = {row["sample_id"]: row for row in sample}
    for annotation in annotations:
        key = by_sample[annotation["sample_id"]]["item_id"]
        assert by_id[key] == (annotation["ai_summary"], annotation["ai_explanation"])
    later = read_csv(ROOT / "data/human_audit/later_session_labels.csv")
    assert {(r["sample_id"], r["column"]) for r in later} == {
        (f"S{i}", "anotattor_2") for i in range(162, 181)}
    assert len(later) == 19
    primary = {r["sample_id"]: r for r in annotations}
    assert all(by_sample[r["sample_id"]]["topic_id"] == "pair01_serbian" for r in later)
    assert all(primary[r["sample_id"]]["anotattor_1"] ==
               primary[r["sample_id"]]["anotattor_2"] for r in later)
    masked_path = ROOT / "results/human_audit/without_later_h2/annotations_masked.csv"
    if masked_path.exists():
        masked = read_csv(masked_path)
        assert len(masked) == 320
        changed = {(a["sample_id"], column)
                   for a, b in zip(annotations, masked, strict=True)
                   for column in a if a[column] != b[column]}
        assert changed == {(r["sample_id"], r["column"]) for r in later}


def main():
    """Fail if source anonymity checks or data integrity checks fail."""
    issues = check_files()
    try:
        check_inputs()
    except (AssertionError, KeyError, ValueError, OSError) as exc:
        issues.append(f"Input integrity check failed: {exc}")
    if issues:
        for issue in issues:
            print(f"FAIL: {issue}")
        return 1
    print("Release file scan and input checks passed; all 320 exact text joins verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
