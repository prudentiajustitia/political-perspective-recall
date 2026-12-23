"""Reconstruct the paper's matched-pair intervals and fixed-roster contrasts.

Uses the recovered sensitivity helper's seed 42 and 10,000 shared pair draws.
No model calls. Output-first scores are checked against raw exact aggregation.
This consolidates the documented table calculations; it is not an original
recovered full-table script.
"""

import importlib.util
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/paper_tables"
SPEC = importlib.util.spec_from_file_location(
    "pair_table_scores", ROOT / "analysis/median/reproduce_median.py")
SCORING = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCORING)


def signflip(values):
    values = np.asarray(values)
    signs = np.asarray(list(product([-1, 1], repeat=len(values))))
    return float((np.abs(signs @ values / len(values)) >=
                  abs(values.mean()) - 1e-12).mean())


def holm(values):
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    running = 0
    for rank, i in enumerate(order):
        running = max(running, (len(values)-rank)*values[i])
        adjusted[i] = min(1, running)
    return adjusted


def contrast(frame, key, groups, column="recall", families=False):
    means = []
    for group in groups:
        subset = frame[frame[key].isin(group)]
        unit = "family" if families else "generator"
        means.append(subset.groupby(["pair", unit])[column].mean().groupby("pair").mean())
    return (means[0]-means[1])*100


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(ROOT / "revision/outputs/cells.csv")
    valid = SCORING.load_valid()
    scores = SCORING.aggregate(valid)
    assert len(frame) == 208 and not frame.duplicated(["generator", "topic_id"]).any()
    assert max(abs(float(scores[(r.generator, r.topic_id)])-r.recall)
               for r in frame.itertuples()) < 1e-12
    grouped = defaultdict(list)
    for row in valid:
        grouped[(row["generator_slug"], row["topic_id"])].append(row)
    decomposition = []
    exact_totals = [Fraction() for _ in range(5)]
    positive_caps = incomplete = unequal_sizes = 0
    for key, rows in grouped.items():
        counts = Counter((row["judge_slug"], row["match_gold_id"])
                         for row in rows if row["match_gold_id"])
        sizes = Counter(row["gen_index"] for row in rows)
        credits = defaultdict(Fraction)
        precision = duplicate = Fraction()
        for row in rows:
            target = row["match_gold_id"]
            if target:
                n = counts[(row["judge_slug"], target)]
                size = sizes[row["gen_index"]]
                credits[target] += Fraction(1, n*size)
                precision += Fraction(1, size*5)
                duplicate += (1-Fraction(1, n))/size/5
        cap = sum((max(Fraction(), credits[g]-1) for g in range(1,6)), Fraction())/5
        recall = scores[key]
        assert 1-recall == 1-precision+duplicate+cap
        values = [recall, precision, 1-precision, duplicate, cap]
        exact_totals = [old+new for old, new in zip(exact_totals, values)]
        positive_caps += cap > 0
        incomplete += min(sizes.values()) < 5
        unequal_sizes += len(set(sizes.values())) > 1
        decomposition.append(dict(generator=key[0], topic_id=key[1],
                                  recall=float(recall), precision=float(precision),
                                  unmatched_loss=float(1-precision), duplicate_loss=float(duplicate),
                                  cap_loss=float(cap), exact_cap_loss=str(cap)))
    pd.DataFrame(decomposition).to_csv(OUT / "precision_decomposition.csv", index=False)
    loss_summary = dict(zip(["recall", "precision", "unmatched_loss", "duplicate_loss", "cap_loss"],
                            [float(value/len(grouped)) for value in exact_totals]))
    loss_summary.update(positive_cap_cells=positive_caps, incomplete_cells=incomplete,
                        unequal_output_panel_size_cells=unequal_sizes)
    (OUT / "precision_decomposition.json").write_text(json.dumps(loss_summary, indent=2)+"\n")
    draws = np.random.default_rng(42).integers(0, 8, (10_000, 8))

    def interval(values):
        return np.quantile(np.asarray(values)[draws].mean(axis=1), [.025, .975])

    models = []
    for slug, group in frame.groupby("generator"):
        values = group.groupby("pair").recall.mean()
        lo, hi = interval(values)
        models.append(dict(generator=slug, model=group.display_name.iloc[0],
                           recall=float(values.mean()), lo95=lo, hi95=hi))
    pd.DataFrame(models).to_csv(OUT / "model_intervals.csv", index=False)

    without = SCORING.aggregate([r for r in valid
                                if r["judge_slug"] != "google/gemini-3.1-pro-preview"])
    panels = {"Original": frame.copy(), "Without Gemini": frame.copy()}
    panels["Without Gemini"]["recall"] = [float(without[(r.generator, r.topic_id)])
                                            for r in frame.itertuples()]
    categories = {"frontier": ["Frontier"], "larger": ["Larger open-weight"],
                  "smaller": ["Smaller open-weight"],
                  "all open": ["Larger open-weight", "Smaller open-weight"]}
    comparisons = [("frontier", "larger"), ("frontier", "smaller"),
                   ("larger", "smaller"), ("frontier", "all open")]
    category_rows, country_rows = [], []
    for panel, data in panels.items():
        rows = []
        for a, b in comparisons:
            values = contrast(data, "category", [categories[a], categories[b]])
            lo, hi = interval(values)
            rows.append(dict(panel=panel, contrast=a+" - "+b,
                             difference_pp=float(values.mean()), lo95_pp=lo, hi95_pp=hi,
                             p_raw=signflip(values)))
        for row, adjusted in zip(rows, holm([r["p_raw"] for r in rows])):
            row["p_holm"] = adjusted
        category_rows.extend(rows)

        for us_models in [8, 6]:
            subset = data[data.country.isin(["USA", "China"])].copy()
            if us_models == 6:
                subset = subset[subset.category != "Smaller open-weight"]
            gaps = subset.pivot_table(index=["generator", "pair"], columns="arm",
                                      values="recall").reset_index()
            gaps["gap"] = gaps.weird-gaps.serbian
            gaps = gaps.merge(subset.drop_duplicates("generator")[["generator", "country"]],
                              on="generator")
            values = [contrast(subset, "country", [["USA"], ["China"]]),
                      contrast(gaps, "country", [["USA"], ["China"]], "gap")]
            rows = []
            for label, x in zip(["Overall recall", "Cultural gap"], values):
                lo, hi = interval(x)
                rows.append(dict(panel=panel, us_models=us_models, china_models=4,
                                 outcome=label, difference_pp=float(x.mean()),
                                 lo95_pp=lo, hi95_pp=hi, p_raw=signflip(x)))
            for row, adjusted in zip(rows, holm([r["p_raw"] for r in rows])):
                row["p_holm"] = adjusted
            country_rows.extend(rows)
    pd.DataFrame(category_rows).to_csv(OUT / "category_contrasts.csv", index=False)
    pd.DataFrame(country_rows).to_csv(OUT / "country_contrasts.csv", index=False)
    subset = frame[frame.country.isin(["USA", "China"])].copy()
    gaps = subset.pivot_table(index=["generator", "pair"], columns="arm",
                              values="recall").reset_index()
    gaps["gap"] = gaps.weird-gaps.serbian
    gaps = gaps.merge(subset.drop_duplicates("generator")[["generator", "country", "family"]],
                      on="generator")
    family_rows = []
    for label, data, column in [("Overall recall", subset, "recall"),
                                ("Cultural gap", gaps, "gap")]:
        values = contrast(data, "country", [["USA"], ["China"]], column, families=True)
        lo, hi = interval(values)
        family_rows.append(dict(outcome=label, difference_pp=float(values.mean()),
                                lo95_pp=lo, hi95_pp=hi, p_raw=signflip(values)))
    for row, adjusted in zip(family_rows, holm([r["p_raw"] for r in family_rows])):
        row["p_holm"] = adjusted
    pd.DataFrame(family_rows).to_csv(OUT / "family_country_contrasts.csv", index=False)
    means = frame.groupby(["category", "arm"]).recall.mean().unstack()
    means["overall"] = (means.weird+means.serbian)/2
    means.to_csv(OUT / "category_means.csv")
    metadata = {"seed": 42, "replicates": 10_000,
                "resampling_unit": "eight matched pairs; selected models fixed",
                "seed_provenance": "Recovered reproduce_sensitivity.py and supervisor_revision/recalculate.py",
                "tail": "Exact two-sided mean sign-flip tail over 256 assignments",
                "holm_families": "four tier contrasts per panel; two country outcomes per panel and roster",
                "source": "Consolidated reconstruction; rounded intervals and tests checked against the current manuscript"}
    (OUT / "provenance.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print("Wrote 13 model intervals, eight tier contrasts and eight country contrasts (seed 42).")


if __name__ == "__main__":
    main()
