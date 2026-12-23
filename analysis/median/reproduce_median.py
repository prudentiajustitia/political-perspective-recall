"""Reproduce the primary pooled median directly from saved canonical judgments.

Run from any directory with the project's .venv/bin/python. The implementation
does not import the existing scoring or reanalysis modules. Exact Fraction
arithmetic implements capped output-first duplicate sharing. The empirical
whole-pair percentile bootstrap is enumerated, so no RNG seed is needed.
Writes beside this script and under output/pdf/paper_figures/.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from fractions import Fraction
from itertools import product
from math import factorial, prod
from pathlib import Path
import csv
import hashlib
import json
import os
import sys
import tempfile

sys.dont_write_bytecode = True
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "bweird-median-matplotlib"))
import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
ROOT = next(parent for parent in HERE.parents if (parent / "data/outputs/judgments.jsonl").exists())
DRAFT = HERE.parents[1]
MODELS = [row["slug"] for row in json.loads((ROOT / "config/models.json").read_text())]


def load_valid():
    raw = [json.loads(line) for line in (ROOT / "data/outputs/judgments.jsonl").read_text().splitlines() if line.strip()]
    latest = {}
    for row in sorted(raw, key=lambda r: r["created_at"]):
        key = (row["generator_slug"], row["topic_id"], row["gen_index"], row["judge_slug"])
        latest[key] = row
    valid = [r for r in latest.values() if r.get("match_gold_id") is not None and not r.get("error")]
    assert len(raw) == 5228 and len(latest) == 5200 and len(valid) == 5184
    assert all(r["generator_family"] != r["judge_family"] for r in valid)
    assert all(r["match_gold_id"] in range(6) for r in valid)
    for r in valid:
        shown = r["match_presented"]
        canonical = r["match_gold_id"]
        assert canonical == 0 if shown == 0 else r["presentation_order"][shown - 1] == canonical
    return valid


def aggregate(valid):
    """Equation: mean_g min(1, sum_k mean_j I(y_jk=g)/n_jg)."""
    cells = defaultdict(list)
    for row in valid:
        cells[(row["generator_slug"], row["topic_id"])].append(row)
    result = {}
    for key, rows in cells.items():
        duplicate_counts = Counter((r["judge_slug"], r["match_gold_id"]) for r in rows if r["match_gold_id"])
        panel_sizes = Counter(r["gen_index"] for r in rows)
        assert set(panel_sizes) == set(range(1, 6))
        credits = defaultdict(Fraction)
        for r in rows:
            ref = r["match_gold_id"]
            if ref:
                credits[ref] += Fraction(1, duplicate_counts[(r["judge_slug"], ref)] * panel_sizes[r["gen_index"]])
        result[key] = sum((min(Fraction(1), credits[g]) for g in range(1, 6)), Fraction()) / 5
    assert len(result) == 208
    return result


def count_vectors(n, k):
    if k == 1:
        yield (n,)
    else:
        for first in range(n + 1):
            for tail in count_vectors(n - first, k - 1):
                yield (first, *tail)


@lru_cache(None)
def bootstrap_vectors(n):
    vectors = [(counts, factorial(n) // prod(factorial(c) for c in counts)) for counts in count_vectors(n, n)]
    assert sum(w for _, w in vectors) == n ** n
    return vectors


def differences(scores, pairs=tuple(range(1, 9))):
    return np.array([[float(scores[(model, f"pair{pair:02}_weird")] - scores[(model, f"pair{pair:02}_serbian")])
                      for pair in pairs] for model in MODELS])


def exact_one_sided_signed_rank(values):
    """Upper-tail Wilcoxon test, dropping zeros and enumerating tied ranks.

    Keep rational pair means exact: floating-point means can split equal
    absolute differences, and the untied exact distribution is wrong here.
    """
    values = [value for value in values if value != 0]
    multiplicity = Counter(abs(value) for value in values)
    ranks_twice = {}
    first_rank = 1
    for magnitude, count in sorted(multiplicity.items()):
        ranks_twice[magnitude] = 2 * first_rank + count - 1
        first_rank += count
    ranks = [ranks_twice[abs(value)] for value in values]
    observed = sum(rank for rank, value in zip(ranks, values) if value > 0)
    upper = sum(sum(rank for rank, sign in zip(ranks, signs) if sign > 0) >= observed
                for signs in product([-1, 1], repeat=len(values)))
    return upper / (2 ** len(values))


def summary(scores, pairs=tuple(range(1, 9))):
    # All stored exact-Fraction differences are terminating decimals here. Round
    # only for consolidating equal float bootstrap medians, never for scoring.
    gaps = np.round(differences(scores, pairs), 12)
    frequencies = Counter()
    for counts, weight in bootstrap_vectors(len(pairs)):
        median = round(float(np.median(np.repeat(gaps, counts, axis=1))), 12)
        frequencies[median] += weight
    N = len(pairs) ** len(pairs)
    cumulative = 0
    low = high = None
    for median, weight in sorted(frequencies.items()):
        cumulative += weight
        if low is None and 40 * cumulative >= N:
            low = median
        if high is None and 40 * cumulative >= 39 * N:
            high = median
    assert cumulative == N
    pair_means = gaps.mean(axis=0)
    rational_means = [sum((scores[(model, f"pair{pair:02}_weird")] -
                          scores[(model, f"pair{pair:02}_serbian")]
                          for model in MODELS), Fraction()) / len(MODELS)
                      for pair in pairs]
    ci_halfwidth = float(t.ppf(.975, len(pairs) - 1) * pair_means.std(ddof=1) / np.sqrt(len(pairs)))
    return {
        "n_models": len(MODELS), "n_pairs": len(pairs), "n_model_pair_gaps": int(gaps.size),
        "pairs": list(pairs), "pooled_median": float(np.median(gaps)),
        "whole_pair_percentile_95_interval": [low, high],
        "positive": int((gaps > 0).sum()), "negative": int((gaps < 0).sum()), "zero": int((gaps == 0).sum()),
        "count_vectors_enumerated": len(bootstrap_vectors(len(pairs))), "ordered_resamples_represented": N,
        "distinct_bootstrap_medians": len(frequencies),
        "supplementary_mean_gap": float(pair_means.mean()),
        "supplementary_mean_gap_t_95_interval": [float(pair_means.mean() - ci_halfwidth), float(pair_means.mean() + ci_halfwidth)],
        "supplementary_one_sided_wilcoxon_p": exact_one_sided_signed_rank(rational_means),
        "mean_recall": float(np.mean([float(v) for (m, topic), v in scores.items() if int(topic[4:6]) in pairs])),
    }


def missing_policies(valid):
    cells = defaultdict(lambda: defaultdict(list))
    for row in valid:
        cells[(row["generator_slug"], row["topic_id"])][row["judge_slug"]].append(row)
    policies = {name: {} for name in ("complete_judges_only", "all_five_intended_lower_bound", "all_observed_including_partial")}
    for key, judges in cells.items():
        judge_recalls = [(len(rows), Fraction(len({r["match_gold_id"] for r in rows if r["match_gold_id"]}), 5)) for rows in judges.values()]
        complete = [recall for n, recall in judge_recalls if n == 5]
        policies["complete_judges_only"][key] = sum(complete, Fraction()) / len(complete)
        policies["all_five_intended_lower_bound"][key] = sum((recall for _, recall in judge_recalls), Fraction()) / 5
        policies["all_observed_including_partial"][key] = sum((recall for _, recall in judge_recalls), Fraction()) / len(judge_recalls)
    return {name: summary(scores) for name, scores in policies.items()}


def render_figure(gaps, result):
    # Keep full re-analysis and the fast PNG-only plotting command in sync.
    sys.path.insert(0, str(ROOT / "figures"))
    from plot_primary_median_gaps import export
    export(HERE, ROOT / "output/pdf/paper_figures")


def main():
    valid = load_valid()
    scores = aggregate(valid)
    with (ROOT / "results/agg/prf_per_topic.csv").open() as handle:
        published = {(r["generator"], r["topic_id"]): float(r["coverage_sum"]) for r in csv.DictReader(handle)}
    assert set(scores) == set(published)
    max_error = max(abs(float(scores[k]) - published[k]) for k in scores)
    assert max_error < 1e-12
    full = summary(scores)
    restricted = summary(scores, pairs=(1, 2, 3, 5, 6, 8))
    assert (full["pooled_median"], full["positive"], full["negative"], full["zero"]) == (0., 46, 51, 7)
    assert full["whole_pair_percentile_95_interval"] == restricted["whole_pair_percentile_95_interval"] == [-.12, .12]
    lojo = {judge: summary(aggregate([r for r in valid if r["judge_slug"] != judge]))
            for judge in sorted({r["judge_slug"] for r in valid})}
    policies = missing_policies(valid)
    result = {"method": "Exact enumeration of empirical whole-pair percentile bootstrap; selected models fixed",
              "random_seed": None, "monte_carlo_iterations": None,
              "quantile_convention": "Inverse CDF at .025 and .975; count-vector multiplicity n! / product(c_i!)",
              "rounding_for_float_median_distribution_only": 12,
              "score_arithmetic": "Exact fractions, capped output-first duplicate-adjusted recall",
              "raw_judgment_file_sha256": hashlib.sha256((ROOT / "data/outputs/judgments.jsonl").read_bytes()).hexdigest(),
              "reproduction": {"valid_decisions": len(valid), "published_cells": len(scores), "maximum_absolute_recall_error": max_error},
              "full": full, "excluding_pairs_4_and_7": restricted, "leave_one_judge_out": lojo,
              "missing_data_policies": policies}
    (HERE / "median_results.json").write_text(json.dumps(result, indent=2) + "\n")
    with (HERE / "model_pair_gaps.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["generator", "pair", "weird_recall", "serbian_recall", "gap", "gap_exact_fraction"])
        writer.writeheader()
        for model in MODELS:
            for pair in range(1, 9):
                w, s = [scores[(model, f"pair{pair:02}_{arm}")] for arm in ("weird", "serbian")]
                writer.writerow({"generator": model, "pair": pair, "weird_recall": float(w), "serbian_recall": float(s),
                                 "gap": float(w - s), "gap_exact_fraction": str(w - s)})
    render_figure(differences(scores), full)
    print(json.dumps({"full": full, "restricted": restricted, "lojo_medians": {j: r["pooled_median"] for j, r in lojo.items()},
                      "missing_policy_medians": {p: r["pooled_median"] for p, r in policies.items()}}, indent=2))


if __name__ == "__main__":
    main()
