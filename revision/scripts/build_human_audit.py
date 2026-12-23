"""Recover audit lookup tables by exact joins to the retained generation texts.

No human label is inferred or changed. Every annotation must match exactly one
(topic, summary, explanation) in the saved generations. Panel votes come from
the deduplicated, family-disjoint, successful adapted judgment records.
"""

import collections
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bweird.analysis import load_panels, resolve_panel  # noqa: E402


def read_jsonl(path):
    """Read nonempty JSONL records without changing their order."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path, rows):
    """Write a table with a stable column order."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def preserve_source_order(full, order):
    """Use the original lookup order without changing any reconstructed record."""
    key = lambda row: (row["model"], row["topic_id"], str(row["gen_index"]))
    by_key = {key(row): row for row in full}
    requested = [key(row) for row in order]
    if len(by_key) != len(full) or len(set(requested)) != len(requested):
        raise ValueError("Output keys and source ordering must be unique")
    if len(order) != len(full) or set(requested) != set(by_key):
        raise ValueError("Source ordering must cover exactly the reconstructed outputs")
    return [by_key[item] for item in requested]


def main():
    """Build the full-output key, sample key and sampled judge votes."""
    out = ROOT / "data/human_audit"
    out.mkdir(parents=True, exist_ok=True)
    topics = {t["topic_id"]: t for t in json.loads((ROOT / "data/topics.json").read_text())}
    title_to_id = {t["topic_title"]: tid for tid, t in topics.items()}
    gold = json.loads((ROOT / "data/gold_standard.json").read_text())["topics"]
    gold_labels = {t["topic_id"]: {p["perspective_id"]: i
                   for i, p in enumerate(t["perspectives"], 1)} for t in gold}
    panels = load_panels(ROOT / "results/adapted/panels.json")
    generations = read_jsonl(ROOT / "data/outputs/generations.jsonl")
    allowed = {g["model_slug"]: set(resolve_panel(g["model_slug"], panels))
               for g in generations}

    last = {}
    for row in read_jsonl(ROOT / "results/adapted/verdicts.jsonl"):
        key = (row["generator"], row["topic_id"], row["generation_id"], row["judge"])
        last[key] = row
    votes = collections.defaultdict(list)
    for (model, topic, generation_id, judge), row in last.items():
        if row.get("status", "ok") != "ok" or judge not in allowed[model]:
            continue
        match = row.get("match")
        label = 0 if match is None else gold_labels[topic][match]
        index = int(generation_id.removeprefix("gen_"))
        votes[model, topic, index].append((judge, label))

    lookup = collections.defaultdict(list)
    full = []
    for generation in generations:
        model, topic = generation["model_slug"], generation["topic_id"]
        for perspective in generation["perspectives"]:
            index = perspective["index"]
            panel = votes[model, topic, index]
            if len(panel) not in (4, 5):
                raise ValueError(f"Unexpected panel size for {model}/{topic}/{index}")
            counter = collections.Counter(v for _, v in panel)
            top = max(counter.values())
            tied = sorted(v for v, count in counter.items() if count == top)
            label = tied[0]  # 0 wins a tie when present; otherwise the lowest ID.
            if len(counter) == 1:
                level = "unanimous_no_match" if label == 0 else "unanimous_match"
            else:
                level = "majority" if top > len(panel) / 2 else "split"
            record = {
                "item_id": f"{model}::{topic}::{index}", "model": model,
                "topic_id": topic, "gen_index": index, "arm": topics[topic]["arm"],
                "topic": topics[topic]["topic_title"],
                "population": topics[topic]["population"],
                "panel_label": label, "panel_votes": " ".join(str(v) for _, v in panel),
                "agreement_level": level, "n_judges": len(panel),
            }
            full.append(record)
            lookup[topic, perspective["summary"], perspective["explanation"]].append(record)

    with (out / "annotations_320.csv").open(newline="", encoding="utf-8-sig") as handle:
        annotations = list(csv.DictReader(handle))
    sample, sampled_votes = [], []
    for annotation in annotations:
        topic = title_to_id[annotation["topic"]]
        matches = lookup[topic, annotation["ai_summary"], annotation["ai_explanation"]]
        if len(matches) != 1:
            raise ValueError(f"Annotation {annotation['sample_id']} has {len(matches)} matches")
        item = matches[0]
        if annotation["population"] != item["population"]:
            raise ValueError(f"Population mismatch for {annotation['sample_id']}")
        for column in ("anotattor_1", "anotattor_2"):
            if annotation[column] not in {"0", "1", "2", "3", "4", "5"}:
                raise ValueError(f"Invalid or missing human label in {column}")
        sample.append({"sample_id": annotation["sample_id"], **item})
        for judge, vote in votes[item["model"], topic, item["gen_index"]]:
            sampled_votes.append({"sample_id": annotation["sample_id"],
                                  "item_id": item["item_id"], "judge": judge, "vote": vote})

    assert len(full) == 1040 and len(sample) == 320
    assert len({r["item_id"] for r in sample}) == 320
    assert set(collections.Counter(r["topic_id"] for r in sample).values()) == {20}
    assert sum(len(v) for v in votes.values()) == 5184
    with (out / "source_output_order.csv").open(newline="", encoding="utf-8-sig") as handle:
        full = preserve_source_order(full, list(csv.DictReader(handle)))
    write_csv(out / "output_key.csv", full)
    write_csv(out / "sample_key.csv", sample)
    write_csv(out / "judge_votes_sample.csv", sampled_votes)
    report = {
        "method": "Exact topic, summary and explanation match; no fuzzy matching or label edits.",
        "full_output_count": len(full), "annotation_count": len(annotations),
        "uniquely_matched_annotations": len(sample),
        "sampled_judge_votes": len(sampled_votes),
        "output_order": "Original lookup ordering from source_output_order.csv; reconstructed values unchanged.",
        "human_human_exact_matches": sum(a["anotattor_1"] == a["anotattor_2"]
                                         for a in annotations),
        "outputs_per_generator": dict(sorted(collections.Counter(r["model"] for r in sample).items())),
    }
    (out / "lookup_reconstruction.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Matched all {len(sample)} annotations uniquely; {len(full)} retained outputs.")


if __name__ == "__main__":
    main()
