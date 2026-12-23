#!/usr/bin/env python3
"""Export recall for every model x topic as TSV (long format), plus a wide
per-model summary.

Recall is read from the pipeline output results/agg/coverage_topic.csv
(column coverage_sum: per reference, sum credit over outputs, cap at 1,
then average the five references). It is also recomputed from
results/agg/cells.csv as a check, and the script stops if the two disagree.

Model category and developer country follow the paper (Table 2 and
Section 3.4 / Appendix B.5).

Outputs:
  results/export/recall_long.tsv        one row per model x topic (208 rows)
  results/export/recall_model_wide.tsv  one row per model: overall, WEIRD, Serbian

Usage:  python3 reanalysis/export_recall_tsv.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "export"

# slug -> (paper name, developer, category, developer country)
MODELS = {
    "google/gemini-3.1-pro-preview":     ("Gemini 3.1 Pro",   "Google",      "Frontier", "USA"),
    "openai/gpt-5.5":                    ("GPT 5.5",          "OpenAI",      "Frontier", "USA"),
    "qwen/qwen3.7-max":                  ("Qwen 3.7 Max",     "Alibaba",     "Frontier", "China"),
    "anthropic/claude-opus-4.8":         ("Claude Opus 4.8",  "Anthropic",   "Frontier", "USA"),
    "x-ai/grok-4.3":                     ("Grok 4.3",         "xAI",         "Frontier", "USA"),
    "deepseek/deepseek-v4-pro":          ("DeepSeek V4 Pro",  "DeepSeek",    "Larger open-weight", "China"),
    "z-ai/glm-5.2":                      ("GLM 5.2",          "Z.ai",        "Larger open-weight", "China"),
    "moonshotai/kimi-k2.6":              ("Kimi K2.6",        "Moonshot AI", "Larger open-weight", "China"),
    "mistralai/mistral-large-2512":      ("Mistral Large 3",  "Mistral AI",  "Larger open-weight", "France"),
    "openai/gpt-oss-120b":               ("GPT-OSS 120B",     "OpenAI",      "Larger open-weight", "USA"),
    "meta-llama/llama-4-maverick":       ("Llama 4 Maverick", "Meta",        "Larger open-weight", "USA"),
    "google/gemma-4-31b-it":             ("Gemma 4 31B",      "Google",      "Smaller open-weight", "USA"),
    "meta-llama/llama-3.3-70b-instruct": ("Llama 3.3 70B",    "Meta",        "Smaller open-weight", "USA"),
}
ORDER = list(MODELS)


def fmt(x):
    return f"{x:.6f}".rstrip("0").rstrip(".") if x else "0"


def main():
    topics = {t["topic_id"]: t for t in json.load(open(ROOT / "data" / "topics.json"))}

    recall = {}
    with open(ROOT / "results" / "agg" / "coverage_topic.csv") as f:
        for r in csv.DictReader(f):
            recall[(r["generator"], r["topic_id"])] = (float(r["coverage_sum"]), int(r["n_golds"]))

    # Independent recomputation from the cell-level weights.
    gold_sum = defaultdict(float)
    with open(ROOT / "results" / "agg" / "cells.csv") as f:
        for r in csv.DictReader(f):
            gold_sum[(r["generator"], r["topic_id"], r["gold_id"])] += float(r["weight"])
    per_topic = defaultdict(list)
    for (g, t, _), s in gold_sum.items():
        per_topic[(g, t)].append(min(s, 1.0))
    for key, (rec, n) in recall.items():
        check = sum(per_topic[key]) / len(per_topic[key])
        assert abs(check - rec) < 1e-9 and len(per_topic[key]) == n, (key, rec, check)

    assert set(g for g, _ in recall) == set(MODELS), "model list mismatch"
    assert len(recall) == len(MODELS) * len(topics) == 208

    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["model", "model_slug", "developer", "category", "developer_country",
            "pair_id", "setting", "topic_id", "topic", "topic_population",
            "recall", "n_references"]
    by_model = defaultdict(lambda: defaultdict(list))
    with open(OUT / "recall_long.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(cols)
        for slug in ORDER:
            name, dev, cat, country = MODELS[slug]
            for tid in sorted(topics, key=lambda t: (topics[t]["pair_id"], topics[t]["arm"] != "weird")):
                t = topics[tid]
                setting = "WEIRD" if t["arm"] == "weird" else "Serbian"
                rec, n = recall[(slug, tid)]
                by_model[slug][setting].append(rec)
                pop = t["population"].removeprefix("people in ").removeprefix("the ")
                w.writerow([name, slug, dev, cat, country, t["pair_id"], setting, tid,
                            t["topic_title"], pop, fmt(rec), n])

    with open(OUT / "recall_model_wide.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["model", "model_slug", "developer", "category", "developer_country",
                    "recall_overall", "recall_weird", "recall_serbian", "gap_weird_minus_serbian"])
        for slug in ORDER:
            name, dev, cat, country = MODELS[slug]
            wv, sv = by_model[slug]["WEIRD"], by_model[slug]["Serbian"]
            mw, ms = sum(wv) / len(wv), sum(sv) / len(sv)
            w.writerow([name, slug, dev, cat, country, fmt((mw + ms) / 2), fmt(mw), fmt(ms), fmt(mw - ms)])
            print(f"{name:18s} R={(mw+ms)/2:.3f} W={mw:.3f} S={ms:.3f}")
    print(f"wrote {OUT/'recall_long.tsv'} and {OUT/'recall_model_wide.tsv'}")


if __name__ == "__main__":
    main()
