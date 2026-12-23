"""Reviewer 1, point 5: English Wikipedia visibility as a topic-level covariate.
Views: monthly user pageviews 2016-01..2025-12 (Wikimedia REST API), collected 2026-12-01.
Length: current wikitext bytes (MediaWiki API), 2026-12-01. One article per topic, chosen before
looking at the association (see visibility_wikipedia.csv). Run from beyond-weird-revision/."""
import numpy as np, pandas as pd
from scipy import stats
v = pd.read_csv("review-4/analyses/visibility_wikipedia.csv")
c = pd.read_csv("outputs/cells.csv")
t = c.groupby("topic_id").recall.mean().rename("recall").reset_index()
d = v.merge(t, on="topic_id"); d["pair"] = d.topic_id.str[4:6].astype(int); d["arm"] = np.where(d.topic_id.str.endswith("weird"), "W", "S")
out = []
for m in ["views_2016_2025", "length_bytes_2026_12"]:
    d["lx"] = np.log(d[m])
    r, p = stats.spearmanr(d.lx, d.recall)
    out.append(f"[{m}] topic level (n=16): Spearman(log visibility, mean recall) = {r:.2f}, p = {p:.2f}; Pearson {stats.pearsonr(d.lx, d.recall)[0]:.2f}")
    W = d[d.arm == "W"].set_index("pair"); S = d[d.arm == "S"].set_index("pair")
    gap = (W.recall - S.recall) * 100; lr = W.lx - S.lx
    out.append(f"  WEIRD article more visible in {(lr>0).sum()} of 8 pairs; mean log ratio {lr.mean():.2f} (x{np.exp(lr.mean()):.1f})")
    rr, pp = stats.spearmanr(lr, gap)
    X = np.column_stack([np.ones(8), lr - lr.mean()]); b, res, *_ = np.linalg.lstsq(X, gap.values, rcond=None)
    # gap at equal visibility (log ratio = 0): intercept of gap ~ lr (uncentred)
    X0 = np.column_stack([np.ones(8), lr.values]); b0 = np.linalg.lstsq(X0, gap.values, rcond=None)[0]
    resid = gap.values - X0 @ b0; s2 = resid @ resid / 6; cov = s2 * np.linalg.inv(X0.T @ X0); se = np.sqrt(np.diag(cov)); tq = stats.t.ppf(.975, 6)
    out.append(f"  pair level (n=8): Spearman(log W/S visibility ratio, gap) = {rr:.2f}, p = {pp:.2f}; slope {b0[1]:.2f} pts per log unit (95% CI {b0[1]-tq*se[1]:.1f} to {b0[1]+tq*se[1]:.1f}), p = {2*stats.t.sf(abs(b0[1]/se[1]),6):.2f}")
    out.append(f"  gap at equal visibility (intercept): {b0[0]:.1f} pts (95% CI {b0[0]-tq*se[0]:.1f} to {b0[0]+tq*se[0]:.1f})")
    out.append("  per pair: " + ", ".join(f"P{p}: ratio x{np.exp(lr[p]):.2g}, gap {gap[p]:+.1f}" for p in range(1, 9)))
    # leave-one-pair-out slope sign stability
    sl = []
    for k in range(1, 9):
        m_ = lr.index != k; Xk = np.column_stack([np.ones(7), lr[m_].values]); sl.append(np.linalg.lstsq(Xk, gap[m_].values, rcond=None)[0][1])
    out.append(f"  leave-one-pair-out slopes: {min(sl):.2f} to {max(sl):.2f}")
open("review-4/analyses/results/visibility.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
