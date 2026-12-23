"""Reviewer 2, point 2: are the shared blind spots a judging artefact?
Per reference: panel recovery rate (all 1,040 outputs, judge-level indicators, judge_ref.csv)
vs. how often the two annotators assigned that reference in the 320-output audit.
Also: per-reference recovery when an output counts for a reference if ANY annotator names it (audit only).
Run from beyond-weird-revision/."""
import numpy as np, pandas as pd
from scipy import stats
jr = pd.read_csv("outputs/judge_ref.csv")
rate = jr.groupby("ref_id").recovered.mean().rename("panel_rate")
S = pd.read_csv("../data/human_audit/sample_key.csv", encoding="utf-8-sig")
A = pd.read_csv("../data/human_audit/annotations_320.csv", encoding="utf-8-sig")
S = S.merge(A[["sample_id", "anotattor_1", "anotattor_2"]], on="sample_id")
rows = []
for _, r in S.iterrows():
    for col in ["anotattor_1", "anotattor_2"]:
        rows.append((r.topic_id, int(r[col]), "human"))
    rows.append((r.topic_id, int(r.panel_label), "panel"))
L = pd.DataFrame(rows, columns=["topic_id", "label", "who"])
L = L[L.label > 0]
L["ref_id"] = L.topic_id + "_p" + L.label.astype(str)
cnt = L.groupby(["ref_id", "who"]).size().unstack(fill_value=0)
d = pd.DataFrame(rate).join(cnt, how="left").fillna(0)
d["topic_id"] = d.index.str.rsplit("_p", n=1).str[0]
# share of a topic's labels (40 human labels, 20 panel labels per topic) that name this reference
d["human_share"] = d.human / 40; d["panel_share"] = d.panel / 20
rho_h, p_h = stats.spearmanr(d.panel_rate, d.human_share)
rho_p, p_p = stats.spearmanr(d.panel_rate, d.panel_share)
r_h = stats.pearsonr(d.panel_rate, d.human_share)[0]
out = []
out.append(f"References: {len(d)}")
out.append(f"Spearman(panel recovery rate over all outputs, human label share in audit) = {rho_h:.2f} (p={p_h:.2g}); Pearson {r_h:.2f}")
out.append(f"Spearman(panel recovery rate, panel label share in audit) = {rho_p:.2f} (benchmark: same sample, panel labels)")
# within-topic version: rank within topic, removes topic-level differences
d["rate_c"] = d.panel_rate - d.groupby("topic_id").panel_rate.transform("mean")
d["hs_c"] = d.human_share - d.groupby("topic_id").human_share.transform("mean")
out.append(f"Within-topic Pearson (centred) = {stats.pearsonr(d.rate_c, d.hs_c)[0]:.2f}")
q = d.panel_rate.quantile([.25, .75])
lo = d[d.panel_rate <= q.iloc[0]]; hi = d[d.panel_rate >= q.iloc[1]]
out.append(f"Bottom quartile of panel rate (n={len(lo)}, rate<= {q.iloc[0]:.2f}): human share mean {lo.human_share.mean():.3f}; top quartile (n={len(hi)}): {hi.human_share.mean():.3f}")
# references humans assign at least as often as an average reference (1/5 of 0.84 matched => ~.17) but panel rate < .3
cand = d[(d.panel_rate < .30)].sort_values("panel_rate")
out.append(f"Refs with panel rate < .30: {len(cand)}; their human shares: " + ", ".join(f"{i.split('_',1)[1]}:{r.panel_rate:.2f}/{r.human_share:.2f}" for i, r in cand.iterrows()))
# 7 refs missed by majority in all 13 generators: compute from judge_ref
g = jr.groupby(["generator", "ref_id"]).recovered.mean().reset_index()
g["maj"] = g.recovered > .5
never = g.groupby("ref_id").maj.sum(); never = never[never == 0].index
out.append(f"Refs recovered by no generator (majority): {len(never)}; human labels on them: {int(d.loc[never,'human'].sum())} of {int(40*d.loc[never,'topic_id'].nunique())} labels on their topics")
open("review-4/analyses/results/human_blindspots.txt", "w").write("\n".join(out) + "\n")
d.to_csv("review-4/analyses/results/human_blindspots_per_reference.csv")
print("\n".join(out))
