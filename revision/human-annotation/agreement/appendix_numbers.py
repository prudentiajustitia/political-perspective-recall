"""Numbers for the paper's judge-vs-human appendix (full annotation file, outcome C).

Usage (from beyond-weird-revision/):
    python3 human-annotation/agreement/appendix_numbers.py \
        human-annotation/completed/annotations_2raters_2026-11-30_complete.csv

Reads results/per_judge.csv and results/agreement_long.csv written by agreement_analysis.py
(run that first on the same file) and adds one exploratory, post hoc analysis: the "any judge"
aggregation rule (an output counts as matched if at least one judge named a reference; the
reference is the most-voted non-zero one, ties to the lowest id). Same pair-cluster bootstrap
(2,000 draws, seed 20261128) as agreement_analysis.py.
"""
import argparse, collections, pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from agreement_analysis import pair_stats, Boot, plurality  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("annotations")
ap.add_argument("--key", default="data/human_audit/sample_key.csv")
ap.add_argument("--key_full", default="data/human_audit/output_key.csv")
ap.add_argument("--res", default="results/human_audit")
a = ap.parse_args()


def any_rule(v):
    nz = collections.Counter(x for x in v if x > 0)
    if not nz: return 0
    top = max(nz.values()); return min(x for x, k in nz.items() if k == top)


key = pd.read_csv(a.key, encoding="utf-8-sig"); key["pair"] = key.topic_id.str.slice(0, 6)
ann = pd.read_csv(a.annotations, encoding="utf-8-sig")
hcols = [c for c in ann.columns if c.lower().startswith(("anot", "annot"))]
D = key.merge(ann[["sample_id"] + hcols], on="sample_id")
votes = [[int(x) for x in str(v).split()] for v in D.panel_votes]
D["plur"] = [plurality(v) for v in votes]; D["anyj"] = [any_rule(v) for v in votes]
assert (D.plur == D.panel_label).all()
boot = Boot(D, 2000, 20261128)

# stack human labels (n = 640)
L = pd.concat([D.assign(h=D[c]) for c in hcols]).dropna(subset=["h"]).reset_index(drop=True)
L["h"] = L.h.astype(int)
Lboot = Boot(L, 2000, 20261128)
out = []
for rule in ["plur", "anyj"]:
    for scope, m in [("all", np.ones(len(L), bool)), ("WEIRD", (L.arm == "weird").values), ("Serbian", (L.arm != "weird").values)]:
        f = lambda ix: pair_stats(L.h.values[ix][m[ix]], L[rule].values[ix][m[ix]], L.topic_id.values[ix][m[ix]])
        s = f(np.arange(len(L)))
        ci = {k: np.nanquantile([f(ix)[k] for ix in Lboot.draws], [.025, .975]) for k in ("kappa_topic", "binary")} if scope == "all" else {}
        out.append(dict(rule=rule, scope=scope, n=s["n"], exact=s["exact"], kappa_topic=s["kappa_topic"],
                        kt_lo=ci.get("kappa_topic", [np.nan] * 2)[0], kt_hi=ci.get("kappa_topic", [np.nan] * 2)[1],
                        binary=s["binary"], human_match=s["match_a"], panel_match=s["match_b"]))
R = pd.DataFrame(out); print(R.round(3).to_string(index=False))

# recall over all 1,040 outputs under plurality vs any-judge labels (distinct references / 5)
F = pd.read_csv(a.key_full, encoding="utf-8-sig")
vf = [[int(x) for x in str(v).split()] for v in F.panel_votes]
F["plur"] = [plurality(v) for v in vf]; F["anyj"] = [any_rule(v) for v in vf]
F["arm"] = np.where(F.topic_id.str.endswith("weird"), "weird", "serbian")
for rule in ["plur", "anyj"]:
    rec = F.groupby(["model", "topic_id", "arm"])[rule].apply(lambda s: len(set(s[s > 0])) / 5).reset_index()
    m = rec.groupby("arm")[rule].mean()
    print(f"recall [{rule}] overall {rec[rule].mean():.3f}  WEIRD {m['weird']:.3f}  Serbian {m['serbian']:.3f}  gap {100*(m['weird']-m['serbian']):+.1f} pts")
R.to_csv(pathlib.Path(a.res) / "any_judge_rule_exploratory.csv", index=False)

# judge-judge benchmark for the appendix table: each judge vs the plurality of the other judges, stacked
V = pd.read_csv("data/human_audit/judge_votes_sample.csv")
tp = key.set_index("sample_id").topic_id
ja, jb, jt = [], [], []
for sid, g in V.groupby("sample_id"):
    for j in g.judge:
        ja.append(int(g[g.judge == j].vote.iloc[0])); jb.append(plurality(g[g.judge != j].vote.astype(int).tolist())); jt.append(tp[sid])
s = pair_stats(np.array(ja), np.array(jb), np.array(jt))
print(f"judge vs other judges (stacked): n {s['n']}  exact {s['exact']:.3f}  kappa_topic {s['kappa_topic']:.3f}  binary {s['binary']:.3f}")
