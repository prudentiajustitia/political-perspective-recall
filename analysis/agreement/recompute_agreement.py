#!/usr/bin/env python3
"""Recompute nominal agreement from saved native judgments (stdlib only).

The main coefficient conditions the chance calculation on topic, since canonical
reference numbers have no common meaning across topics. Exact Fractions avoid
rounding during coincidence accumulation. Failed calls are excluded; the final
record per generator/topic/output/judge supersedes earlier retry records.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random


def coincidence_parts(items):
    """Return N, observed off-diagonal mass A, expected mass B, and agreement.

    Each item supplies m/(m-1) weighted ordered rating pairs. Summed category
    marginals therefore equal rating counts. Expected coincidences are based on
    random pairing without replacement within the supplied set of items.
    """
    kept = [Counter(x) for x in items if len(x) >= 2]
    marginals = Counter()
    a = Fraction(0)
    item_agreement = Fraction(0)
    all_pair_agree = all_pairs = 0
    for c in kept:
        m = sum(c.values())
        agree = sum(n * (n - 1) for n in c.values())
        a += Fraction(m * (m - 1) - agree, m - 1)
        item_agreement += Fraction(agree, m * (m - 1))
        all_pair_agree += agree
        all_pairs += m * (m - 1)
        marginals.update(c)
    n = sum(marginals.values())
    b = Fraction(n * n - sum(x*x for x in marginals.values()), n-1) if n > 1 else Fraction(0)
    return {
        "n_items": len(kept), "n_ratings": n,
        "A": a, "B": b,
        "alpha": float(1 - a/b) if b else None,
        "raw_agreement_item_equal": float(item_agreement/len(kept)) if kept else None,
        "raw_agreement_coincidence_weighted": float(1-a/n) if n else None,
        "raw_agreement_rating_pair_weighted": all_pair_agree/all_pairs if all_pairs else None,
    }


def conditioned(by_topic):
    parts = [coincidence_parts(items) for items in by_topic.values()]
    a = sum((x["A"] for x in parts), Fraction(0))
    b = sum((x["B"] for x in parts), Fraction(0))
    return float(1-a/b) if b else None


def label_permutation(by_topic, rng):
    """Each topic receives its own permutation of reference labels; 0 stays 0."""
    out = {}
    for tid, items in sorted(by_topic.items()):
        labels = list(range(1, 6))
        rng.shuffle(labels)
        mapping = {0: 0, **dict(zip(range(1, 6), labels))}
        out[tid] = [[mapping[label] for label in item] for item in items]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--permutations", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261104)
    args = ap.parse_args()
    # Hand-derived small cases check the finite-sample coincidence formula.
    assert coincidence_parts([[1, 1], [2, 2]])["alpha"] == 1.0
    assert coincidence_parts([[1, 1], [1, 2]])["alpha"] == 0.0
    assert coincidence_parts([[1, 1], [1, 1]])["alpha"] is None
    assert conditioned({"a": [[1, 1], [2, 2]], "b": [[1, 2], [1, 2]]}) == 0.25
    root, out = args.root.resolve(), args.out.resolve()
    raw_path = root / "data/outputs/judgments.jsonl"
    topics_path = root / "data/gold_standard.json"
    cfg = json.loads((root / "config/judges.json").read_text())
    topics = {t["topic_id"]: t for t in json.loads(topics_path.read_text())["topics"]}
    base = {j["slug"]: j["family"] for j in cfg["panel"]}
    latest = {}
    raw_count = 0
    for line in raw_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        raw_count += 1
        if r.get("role", "panel") != "panel":
            continue
        key = (r["generator_slug"], r["topic_id"], r["gen_index"], r["judge_slug"])
        latest[key] = r
    items = defaultdict(list)
    missing = 0
    for (gen, tid, idx, judge), r in latest.items():
        fam = r["generator_family"]
        intended = set(base)
        same = [j for j, f in base.items() if f == fam]
        for j in same:
            intended.remove(j)
            intended.add(cfg["substitutes"][fam]["slug"])
        assert len(intended) == 5
        assert judge in intended, (gen, judge)
        assert r["judge_family"] != fam
        label = r.get("match_gold_id")
        if label is None:
            missing += 1
            continue
        assert isinstance(label, int) and 0 <= label <= 5
        items[(gen, tid, idx)].append(label)
    by_topic = defaultdict(list)
    for (_, tid, _), labels in items.items():
        by_topic[tid].append(labels)
    assert len(latest) == 5200
    assert len(items) == 1040
    assert sum(map(len, items.values())) == 5184
    assert Counter(map(len, items.values())) == Counter({5: 1024, 4: 16})
    assert sum(label == 0 for ls in items.values() for label in ls) == 1658
    summaries = {}
    per_topic = []
    for tid in sorted(by_topic):
        part = coincidence_parts(by_topic[tid])
        per_topic.append({"topic_id": tid, "arm": topics[tid]["arm"], **part})
    rng = random.Random(args.seed)
    permutations = []
    for scope in ("overall", "weird", "serbian"):
        subset = {tid: ls for tid, ls in by_topic.items() if scope == "overall" or topics[tid]["arm"] == scope}
        flat = [ls for labels in subset.values() for ls in labels]
        global_parts = coincidence_parts(flat)
        bin_parts = coincidence_parts([[int(l > 0) for l in ls] for ls in flat])
        nominal_conditioned = conditioned(subset)
        binary_by_topic = {tid: [[int(l > 0) for l in ls] for ls in labels] for tid, labels in subset.items()}
        old_values = []
        for run in range(args.permutations):
            perm = label_permutation(subset, rng)
            old = coincidence_parts([ls for labels in perm.values() for ls in labels])["alpha"]
            new = conditioned(perm)
            assert new == nominal_conditioned
            old_values.append(old)
            if run < 10:
                permutations.append({"scope": scope, "iteration": run, "old_global_alpha": old, "topic_conditioned_alpha": new})
        summaries[scope] = {
            **global_parts,
            "global_positional_alpha": global_parts["alpha"],
            "topic_conditioned_alpha": nominal_conditioned,
            "binary_global_alpha": bin_parts["alpha"],
            "binary_topic_conditioned_alpha": conditioned(binary_by_topic),
            "binary_raw_agreement_item_equal": bin_parts["raw_agreement_item_equal"],
            "old_global_alpha_relabel_min": min(old_values),
            "old_global_alpha_relabel_max": max(old_values),
            "topic_alpha_min": min(coincidence_parts(x)["alpha"] for x in subset.values()),
            "topic_alpha_max": max(coincidence_parts(x)["alpha"] for x in subset.values()),
        }
    results = {
        "source": "data/outputs/judgments.jsonl", "source_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "root": ".", "raw_records": raw_count, "unique_intended_decisions": len(latest),
        "valid_decisions": sum(map(len, items.values())), "missing_decisions": missing,
        "seed": args.seed, "permutations": args.permutations,
        "scopes": summaries,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "agreement_results.json").write_text(json.dumps(results, indent=2, default=str)+"\n")
    for filename, rows in (("agreement_by_topic.csv", per_topic), ("relabeling_examples.csv", permutations)):
        with (out / filename).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
