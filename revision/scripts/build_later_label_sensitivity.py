"""Mask only the documented later-session annotator-2 labels in a derived copy.

The original completed sheet is never modified. The mask is based on explicit
sample IDs reported in the research note, not inferred from label agreement.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_table(path):
    """Read a CSV while retaining its column order."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def main():
    """Validate the documented mask and write the sensitivity input and audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path,
                        default=ROOT / "data/human_audit/annotations_320.csv")
    parser.add_argument("--mask", type=Path,
                        default=ROOT / "data/human_audit/later_session_labels.csv")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "results/human_audit/without_later_h2/annotations_masked.csv")
    parser.add_argument("--report", type=Path,
                        default=ROOT / "results/human_audit/without_later_h2/mask_report.json")
    args = parser.parse_args()
    inputs = {args.annotations.resolve(), args.mask.resolve()}
    outputs = {args.out.resolve(), args.report.resolve()}
    if inputs & outputs or len(outputs) != 2:
        raise ValueError("Sensitivity outputs must be distinct and must not overwrite input files")
    before = hashlib.sha256(args.annotations.read_bytes()).hexdigest()
    columns, rows = read_table(args.annotations)
    if len(rows) != 320 or any(row["anotattor_1"] not in {"0", "1", "2", "3", "4", "5"}
                               for row in rows):
        raise ValueError("Expected the completed 320-row sheet with all annotator-1 labels")
    _, mask = read_table(args.mask)
    by_id = {row["sample_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Annotation sample IDs must be unique")
    requested = [(row["sample_id"], row["column"]) for row in mask]
    if len(set(requested)) != len(requested):
        raise ValueError("The exclusion mask has duplicate entries")
    expected = {(f"S{i}", "anotattor_2") for i in range(162, 181)}
    if set(requested) != expected:
        raise ValueError("The documented mask is S162-S180, annotator 2 only")
    selected = []
    for sample_id, column in requested:
        if sample_id not in by_id or column not in columns:
            raise ValueError(f"Unknown sample or column in the mask: {sample_id}/{column}")
        row = by_id[sample_id]
        if row["topic"] != "Partisans vs. Chetniks (Serbia)":
            raise ValueError(f"Unexpected topic for later-session item {sample_id}")
        if row[column] not in {"0", "1", "2", "3", "4", "5"}:
            raise ValueError(f"Missing or invalid primary label for {sample_id}")
        selected.append(row)
    agreement = sum(row["anotattor_1"] == row["anotattor_2"] for row in selected)
    derived = [dict(row) for row in rows]
    derived_by_id = {row["sample_id"]: row for row in derived}
    for sample_id, column in requested:
        derived_by_id[sample_id][column] = ""
    differences = [(original["sample_id"], column)
                   for original, masked in zip(rows, derived, strict=True)
                   for column in columns if original[column] != masked[column]]
    if set(differences) != expected:
        raise ValueError("The derived sheet changed cells outside the declared mask")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(derived)
    report = {
        "mask_provenance": "Explicit IDs in the research note, independently confirmed as missing H2 entries in the supplied earlier 2026-11-28 sheet; checked against the completed sheet.",
        "primary_annotation_sha256": before,
        "rows_retained": len(derived), "annotator_1_labels_retained": 320,
        "annotator_2_labels_masked": len(requested),
        "annotator_2_labels_retained": sum(row["anotattor_2"] != "" for row in derived),
        "items_with_both_labels": sum(row["anotattor_1"] != "" and row["anotattor_2"] != "" for row in derived),
        "masked_ids": [sample_id for sample_id, _ in requested],
        "original_masked_labels_equal_annotator_1": agreement,
        "annotation_version_note": "The completed sheet also changes H1 S180 from 4 to 2 relative to the earlier sheet. This sensitivity retains completed H1=2 and masks only H2.",
        "interpretation": "Observed equality does not establish whether labels were produced independently. The primary completed sheet is unchanged.",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    if hashlib.sha256(args.annotations.read_bytes()).hexdigest() != before:
        raise ValueError("The primary annotation sheet was unexpectedly changed")
    print(f"Masked {len(requested)} annotator-2 labels in a derived copy; 301 items retain both labels.")


if __name__ == "__main__":
    main()
